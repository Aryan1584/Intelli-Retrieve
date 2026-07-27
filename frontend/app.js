const API  = 'http://localhost:8080';
const DIMS = 16;
const COL  = { cs:'#007fa3', math:'#7c3aed', food:'#d97706', sports:'#15803d', doc:'#D4A017', default:'#64748b' };
const DIM_COL = ['#007fa3','#007fa3','#007fa3','#007fa3','#7c3aed','#7c3aed','#7c3aed','#7c3aed','#d97706','#d97706','#d97706','#d97706','#15803d','#15803d','#15803d','#15803d'];

let allItems = [];
let pcaPoints = [];
let hitIds = new Set();
let queryPt = null;
let hoverItem = null;
let pulse = 0;
let selAlgo = 'hnsw';
let searchResults = [];
let zoomLevel = 1;
let panX = 0;
let panY = 0;

function switchTab(name) {
  document.querySelectorAll('.tab').forEach((t,i) => {
    const names = ['search','docs','rag'];
    t.classList.toggle('on', names[i] === name);
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('on'));
  document.getElementById('tab-' + name).classList.add('on');
  if (name === 'docs') loadDocList();
}

const KW = {
  cs:     ['algorithm','data','tree','graph','array','linked','hash','stack','queue','sort','binary','dynamic','programming','recursion','complexity','pointer','node','search','insert','bfs','dfs','heap','trie'],
  math:   ['calculus','matrix','probability','theorem','integral','derivative','linear','algebra','equation','function','prime','modular','combinatorics','permutation','eigenvalue','statistics','proof'],
  food:   ['food','pizza','sushi','ramen','pasta','recipe','cook','eat','restaurant','dish','ingredient','flavor','spice','noodle','bread','croissant','taco','fish','rice','soup'],
  sports: ['sport','basketball','football','tennis','chess','swim','game','play','score','team','athlete','competition','match','tournament','olympic','dribble','tackle','serve']
};

function textToEmbedding(text) {
  const t = text.toLowerCase();
  const ws = t.split(/\s+/);
  const s = {cs:0,math:0,food:0,sports:0};
  for (const w of ws) {
    for (const [cat, kws] of Object.entries(KW)) {
      for (const kw of kws) {
        if (w.includes(kw) || kw.startsWith(w)) {
          s[cat] += 0.35;
          break;
        }
      }
    }
  }
  const mx = Math.max(...Object.values(s), 0.01);
  const n = v => Math.min(v/mx*0.88, 0.94);
  const jitter = () => (Math.random()-.5)*.04;
  const emb = new Array(16).fill(0.08);
  const fill = (i, score) => {
    if (score < .01) return;
    const b = n(score);
    emb[i]   = Math.max(.05, b + jitter());
    emb[i+1] = Math.max(.05, b + jitter());
    emb[i+2] = Math.max(.05, b*.92 + jitter());
    emb[i+3] = Math.max(.05, b*.87 + jitter());
  };
  fill(0, s.cs);
  fill(4, s.math);
  fill(8, s.food);
  fill(12, s.sports);
  return emb;
}

function pca2D(embs) {
  const n = embs.length;
  const d = embs[0].length;
  if (n < 2) return embs.map(() => [0,0]);
  const mean = new Array(d).fill(0);
  for (const e of embs) for (let i = 0; i < d; i++) mean[i] += e[i]/n;
  const X = embs.map(e => e.map((v,i) => v - mean[i]));
  function powerIter(X, excl) {
    let v = new Array(d).fill(0).map(() => Math.random() - .5);
    if (excl) {
      let dot = v.reduce((s, vi, i) => s + vi*excl[i], 0);
      v = v.map((vi, i) => vi - dot*excl[i]);
    }
    let nrm = Math.sqrt(v.reduce((s, vi) => s + vi*vi, 0));
    v = v.map(vi => vi / nrm);
    for (let it = 0; it < 200; it++) {
      const Xv = X.map(xi => xi.reduce((s, xij, j) => s + xij*v[j], 0));
      const nv = new Array(d).fill(0);
      for (let k = 0; k < n; k++) for (let j = 0; j < d; j++) nv[j] += X[k][j] * Xv[k];
      if (excl) {
        let dot = nv.reduce((s, vi, i) => s + vi*excl[i], 0);
        for (let i = 0; i < d; i++) nv[i] -= dot*excl[i];
      }
      nrm = Math.sqrt(nv.reduce((s, vi) => s + vi*vi, 0));
      if (nrm < 1e-10) break;
      const prev = v.slice();
      v = nv.map(vi => vi / nrm);
      if (v.reduce((s, vi, i) => s + (vi - prev[i])**2, 0) < 1e-12) break;
    }
    return v;
  }
  const pc1 = powerIter(X, null);
  const pc2 = powerIter(X, pc1);
  return X.map(x => [x.reduce((s, v, i) => s + v*pc1[i], 0), x.reduce((s, v, i) => s + v*pc2[i], 0)]);
}

const sc = document.getElementById('scatter');
const ctx = sc.getContext('2d');
let bounds = {minX:-1, maxX:1, minY:-1, maxY:1};

function setupCanvas() {
  const rect = sc.parentElement.getBoundingClientRect();
  sc.width = rect.width || 800;
  sc.height = rect.height || 600;
}

function resize() {
  setupCanvas();
}

window.addEventListener('resize', resize);

function w2c(wx, wy) {
  const P = 70;
  const W = sc.width;
  const H = sc.height;
  const rx = bounds.maxX - bounds.minX || 1;
  const ry = bounds.maxY - bounds.minY || 1;
  return [
    P + ((wx - bounds.minX) / rx) * (W - 2*P) + panX,
    H - P - ((wy - bounds.minY) / ry) * (H - 2*P) + panY
  ];
}

function drawFrame() {
  const W = sc.width;
  const H = sc.height;
  
  // FIX: Canvas ko transparent clear kiya taaki CSS wali background image piche saaf dikhe
  ctx.clearRect(0, 0, W, H);
  
  // Minimal axis labels
  ctx.fillStyle = '#64748b';
  ctx.font = 'bold 12px Fira Code,monospace';
  ctx.fillText('PC₁ →', W/2 - 50, H - 18);
  ctx.save();
  ctx.translate(18, H/2 + 60);
  ctx.rotate(-Math.PI/2);
  ctx.fillText('PC₂ →', 0, 0);
  ctx.restore();
  
  // Transparent space title header
  ctx.fillStyle = '#142033';
  ctx.font = 'bold 13px Fira Code,monospace';
  ctx.fillText('2D PCA Projection  ·  Semantic Space', 80, 28);

  // Dynamic Query Vectors Path Connections
  if (queryPt && hitIds.size > 0) {
    const [qx, qy] = w2c(queryPt.x, queryPt.y);
    for (const pt of pcaPoints) {
      if (!hitIds.has(pt.item.id)) continue;
      const [px, py] = w2c(pt.x, pt.y);
      const grad = ctx.createLinearGradient(qx, qy, px, py);
      grad.addColorStop(0, 'rgba(124, 58, 237, 0.35)');
      grad.addColorStop(1, 'rgba(0, 127, 163, 0.12)');
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5,5]);
      ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(px, py); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Live Vector Points Engine Rendering
  for (const pt of pcaPoints) {
    const [cx, cy] = w2c(pt.x, pt.y);
    const col = COL[pt.item.category] || COL.default;
    const isHit = hitIds.has(pt.item.id);
    const baseR = isHit ? 10 : 7;
    
    if (isHit) {
      const pr = baseR + 8 + Math.sin(pulse) * 3;
      ctx.beginPath(); ctx.arc(cx, cy, pr, 0, 2*Math.PI);
      ctx.strokeStyle = col + '55';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    
    // Soft aura effect
    ctx.save();
    const shadowGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, baseR * 3.5);
    shadowGrad.addColorStop(0, col);
    shadowGrad.addColorStop(0.3, col + '44');
    shadowGrad.addColorStop(1, 'transparent');
    ctx.beginPath(); ctx.arc(cx, cy, baseR * 3.5, 0, 2*Math.PI);
    ctx.fillStyle = shadowGrad;
    ctx.fill();
    ctx.restore();
    
    // Vector Core Node
    ctx.beginPath(); ctx.arc(cx, cy, baseR, 0, 2*Math.PI);
    ctx.fillStyle = col;
    ctx.fill();

    // Center dot
    ctx.beginPath(); ctx.arc(cx, cy, baseR * 0.3, 0, 2*Math.PI);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    
    if (hoverItem && hoverItem.id === pt.item.id) {
      ctx.beginPath(); ctx.arc(cx, cy, baseR + 6, 0, 2*Math.PI);
      ctx.strokeStyle = '#142033';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // Active User Query Anchor representation
  if (queryPt) {
    const [qx, qy] = w2c(queryPt.x, queryPt.y);
    ctx.save();
    ctx.translate(qx, qy);
    
    ctx.shadowColor = 'rgba(232, 174, 28, 0.76)';
    ctx.shadowBlur = 12;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = (i*Math.PI/5) - Math.PI/2;
      const rr = i % 2 === 0 ? 13 : 5;
      if (i === 0) ctx.moveTo(Math.cos(a)*rr, Math.sin(a)*rr);
      else ctx.lineTo(Math.cos(a)*rr, Math.sin(a)*rr);
    }
    ctx.closePath();
    ctx.fillStyle = '#D4A017';
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.restore();
    
    ctx.fillStyle = '#334155';
    ctx.font = 'bold 11px Fira Code,monospace';
    ctx.fillText('query', qx + 18, qy + 5);
  }

  if (!pcaPoints.length) {
    ctx.fillStyle = '#64748b';
    ctx.font = '14px Fira Code,monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Connecting to VectorDB…', W/2, H/2);
    ctx.textAlign = 'left';
  }

  pulse += 0.05;
  requestAnimationFrame(drawFrame);
}

sc.addEventListener('mousemove', e => {
  const rect = sc.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  hoverItem = null;
  let best = 18;
  for (const pt of pcaPoints) {
    const [cx, cy] = w2c(pt.x, pt.y);
    const d = Math.hypot(mx-cx, my-cy);
    if (d < best) { best = d; hoverItem = pt.item; }
  }
  const tip = document.getElementById('tip');
  if (hoverItem) {
    const col = COL[hoverItem.category] || COL.default;
    tip.style.display = 'block';
    tip.style.left = (e.clientX + 14) + 'px';
    tip.style.top = (e.clientY - 8) + 'px';
    tip.innerHTML = `<span style="color:${col}">[${hoverItem.category}]</span><br>${hoverItem.metadata}`;
  } else {
    tip.style.display = 'none';
  }
});

sc.addEventListener('mouseleave', () => {
  hoverItem = null;
  document.getElementById('tip').style.display = 'none';
});

sc.addEventListener('wheel', (e) => {
  e.preventDefault();
  const factor = e.deltaY > 0 ? 0.9 : 1.1;
  const newZoom = Math.max(0.5, Math.min(3, zoomLevel * factor));
  const zoomDelta = newZoom - zoomLevel;
  zoomLevel = newZoom;
  panX -= e.offsetX * zoomDelta * 0.1;
  panY -= e.offsetY * zoomDelta * 0.1;
}, { passive: false });

let isPanning = false;
let panStart = { x: 0, y: 0 };
sc.addEventListener('mousedown', (e) => {
  if (e.button === 1) {
    isPanning = true;
    panStart = { x: e.clientX - panX, y: e.clientY - panY };
  }
});
sc.addEventListener('mousemove', (e) => {
  if (isPanning) {
    panX = e.clientX - panStart.x;
    panY = e.clientY - panStart.y;
  }
});
sc.addEventListener('mouseup', () => { isPanning = false; });

async function loadItems() {
  try {
    const r = await fetch(API + '/items');
    allItems = await r.json();
    if (allItems.length >= 2) {
      const coords = pca2D(allItems.map(v => v.embedding));
      pcaPoints = allItems.map((item, i) => ({x: coords[i][0], y: coords[i][1], item}));
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of pcaPoints) {
        x0 = Math.min(x0, p.x);
        x1 = Math.max(x1, p.x);
        y0 = Math.min(y0, p.y);
        y1 = Math.max(y1, p.y);
      }
      const px = (x1 - x0) * .18 || .1;
      const py = (y1 - y0) * .18 || .1;
      bounds = {minX: x0 - px, maxX: x1 + px, minY: y0 - py, maxY: y1 + py};
    }
    document.getElementById('statsLabel').textContent = allItems.length + ' vectors · ' + DIMS + ' dims';
  } catch (_) {}
}

function setAlgo(el) {
  document.querySelectorAll('.algo-btn').forEach(b => b.classList.remove('on'));
  el.classList.add('on');
  selAlgo = el.dataset.algo;
}

async function runSearch() {
  const text = document.getElementById('qInput').value.trim();
  if (!text) return;
  const emb = textToEmbedding(text);
  const k = parseInt(document.getElementById('kSlider').value, 10);
  const metric = document.getElementById('metric').value;
  const url = `${API}/search?v=${emb.join(',')}&k=${k}&metric=${metric}&algo=${selAlgo}`;
  try {
    const r = await fetch(url);
    const data = await r.json();
    searchResults = data.results || [];
    hitIds = new Set(searchResults.map(r => r.id));
    const us = data.latencyUs || 0;
    document.getElementById('latBig').textContent = us < 1000 ? us + ' μs' : (us/1000).toFixed(2) + ' ms';
    document.getElementById('latSub').textContent = selAlgo.toUpperCase() + '  ·  ' + metric + '  ·  k=' + k;
    if (searchResults.length > 0) {
      let sx = 0, sy = 0, sw = 0;
      for (let i = 0; i < Math.min(3, searchResults.length); i++) {
        const pt = pcaPoints.find(p => p.item.id === searchResults[i].id);
        if (pt) {
          const w = 1/(i+1);
          sx += pt.x * w;
          sy += pt.y * w;
          sw += w;
        }
      }
      if (sw > 0) queryPt = {x: sx/sw + (Math.random()-.5)*.015, y: sy/sw + (Math.random()-.5)*.015};
    }
    renderResults(searchResults);
    drawVecChart(emb);
  } catch (_) {
    alert('Cannot reach server — is it running on :8080?');
  }
}

document.getElementById('qInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch();
});

function renderResults(results) {
  if (!results || !results.length) {
    document.getElementById('results').innerHTML = '<div class="empty-state">No results</div>';
    return;
  }
  document.getElementById('results').innerHTML = results.map((r, i) => {
    const col = COL[r.category] || COL.default;
    return `<div class="rcard" onmouseenter="hoverItem={id:${r.id}}" onmouseleave="hoverItem=null">
      <div class="rrank">#${i+1} NEAREST</div>
      <div class="rmeta">${r.metadata}</div>
      <div class="rfoot">
        <span class="rcat" style="background:${col}18;color:${col};border:1px solid ${col}44">${r.category.toUpperCase()}</span>
        <span class="rdist">dist: ${r.distance.toFixed(5)}</span>
        <button class="del" onclick="deleteItem(${r.id})">✕</button>
      </div>
    </div>`;
  }).join('');
}

function drawVecChart(emb) {
  const vc = document.getElementById('vecCvs');
  const W = vc.parentElement.clientWidth;
  vc.width = W;
  const vx = vc.getContext('2d');
  vx.clearRect(0, 0, W, 76);
  vx.fillStyle = '#f0f4f8';
  vx.fillRect(0, 0, W, 76);
  const bw = (W - 4) / DIMS;
  for (let i = 0; i < DIMS; i++) {
    const h = emb[i] * 58;
    const x = 2 + i * bw;
    const col = DIM_COL[i];
    vx.shadowColor = col;
    vx.shadowBlur = 5;
    vx.fillStyle = col + 'aa';
    vx.fillRect(x + 1, 63 - h, bw - 2, h);
  }
  vx.shadowBlur = 0;
  vx.font = '8px monospace';
  vx.textAlign = 'center';
  [['CS',0],['MATH',4],['FOOD',8],['SPORT',12]].forEach(([lbl, gi], i) => {
    vx.fillStyle = Object.values(COL)[i] + '77';
    vx.fillText(lbl, 2 + (gi + 1.5) * bw, 74);
  });
  vx.textAlign = 'left';
}

async function runBenchmark() {
  const text = document.getElementById('qInput').value.trim() || 'binary tree algorithm';
  const emb = textToEmbedding(text);
  const metric = document.getElementById('metric').value;
  try {
    const r = await fetch(`${API}/benchmark?v=${emb.join(',')}&k=5&metric=${metric}`);
    const d = await r.json();
    document.getElementById('benchSec').style.display = 'block';
    const mx = Math.max(d.bruteforceUs, d.kdtreeUs, d.hnswUs, 1);
    document.getElementById('benchBars').innerHTML = [
      {lbl:'Brute Force', us:d.bruteforceUs, col:'#f38ba8'},
      {lbl:'KD-Tree', us:d.kdtreeUs, col:'#89dceb'},
      {lbl:'HNSW', us:d.hnswUs, col:'#7c3aed'}
    ].map(({lbl, us, col}) => {
      const pct = Math.max((us / mx) * 100, 2);
      const disp = us < 1000 ? us + ' μs' : (us / 1000).toFixed(2) + ' ms';
      return `<div class="brow"><div class="blabel"><span style="color:${col}">${lbl}</span><span style="color:var(--muted)">${disp}</span></div><div class="btrack"><div class="bfill" style="width:${pct}%;background:${col}"></div></div></div>`;
    }).join('');
  } catch (_) {}
}

async function loadHNSW() {
  try {
    const r = await fetch(API + '/hnsw-info');
    const d = await r.json();
    const maxN = d.nodesPerLayer[0] || 1;
    document.getElementById('layers').innerHTML = d.nodesPerLayer.map((cnt, lyr) => {
      const pct = Math.max((cnt / maxN) * 100, 2);
      const edg = d.edgesPerLayer[lyr] || 0;
      return `<div class="lrow"><div class="lnum">L${lyr}</div><div class="ltrack"><div class="lfill" style="width:${pct}%"></div></div><div class="lcount">${cnt}n · ${edg}e</div></div>`;
    }).join('') || '<div class="empty-state">Empty</div>';
  } catch (_) {}
}

async function addVector() {
  const meta = document.getElementById('addMeta').value.trim();
  const cat = document.getElementById('addCat').value;
  if (!meta) return;
  const emb = textToEmbedding(meta + ' ' + cat);
  try {
    await fetch(API + '/insert', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({metadata: meta, category: cat, embedding: emb})
    });
    document.getElementById('addMeta').value = '';
    await loadItems();
    loadHNSW();
  } catch (_) {}
}

async function deleteItem(id) {
  try {
    await fetch(`${API}/delete/${id}`, {method:'DELETE'});
    searchResults = searchResults.filter(r => r.id !== id);
    hitIds.delete(id);
    renderResults(searchResults);
    await loadItems();
    loadHNSW();
  } catch (_) {}
}

async function checkOllamaStatus() {
  try {
    const r = await fetch(API + '/status');
    const d = await r.json();
    const badge = document.getElementById('ollamaBadge');
    const box = document.getElementById('ollamaStatus');
    if (d.ollamaAvailable) {
      badge.className = 'badge ok';
      badge.textContent = 'OLLAMA ✓';
      box.className = 'ollama-status ok';
      box.innerHTML = `<span style="color:var(--green)">● Online</span><br>` +
        `Embed: <span style="color:var(--accent)">${d.embedModel}</span><br>` +
        `Generate: <span style="color:var(--accent)">${d.genModel}</span><br>` +
        `Dims: <span style="color:var(--muted)">${d.docDims||'(first insert sets this)'}</span><br>` +
        `Documents: <span style="color:var(--text)">${d.docCount}</span>`;
    } else {
      badge.className = 'badge err';
      badge.textContent = 'OLLAMA ✗';
      box.className = 'ollama-status err';
      box.innerHTML = `<span style="color:var(--red)">● Offline</span><br><br>` +
        `To enable RAG features:<br>` +
        `<span style="color:var(--muted)">1. Install from ollama.com<br>` +
        `2. ollama pull nomic-embed-text<br>` +
        `3. ollama pull llama3.2</span>`;
    }
  } catch (_) {}
}

async function insertDocument() {
  const title = document.getElementById('docTitle').value.trim();
  const text = document.getElementById('docText').value.trim();
  const btn = document.getElementById('insertDocBtn');
  const status = document.getElementById('insertStatus');
  if (!title || !text) {
    status.textContent = '⚠ Need both a title and text.';
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Embedding…';
  status.innerHTML = '<span class="status-text">Calling Ollama nomic-embed-text…</span>';

  try {
    const r = await fetch(API + '/doc/insert', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({title, text})
    });
    const d = await r.json();
    if (d.error) {
      status.innerHTML = `<span style="color:var(--red)">✗ ${d.error}</span>`;
    } else {
      status.innerHTML = `<span style="color:var(--green)">✓ Inserted ${d.chunks} chunk(s) · ${d.dims}D embeddings</span>`;
      document.getElementById('docTitle').value = '';
      document.getElementById('docText').value = '';
      const emb16 = textToEmbedding(title + ' ' + text);
      fetch(API + '/insert', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({metadata: title, category: 'doc', embedding: emb16})
      }).then(() => { loadItems().then(loadHNSW); });
      loadDocList();
      checkOllamaStatus();
    }
  } catch (_) {
    status.innerHTML = '<span style="color:var(--red)">✗ Server error</span>';
  }

  btn.disabled = false;
  btn.textContent = '⚡ Embed & Insert';
}

async function loadDocList() {
  try {
    const r = await fetch(API + '/doc/list');
    const docs = await r.json();
    document.getElementById('docCountLabel').textContent = docs.length;
    if (!docs.length) {
      document.getElementById('docList').innerHTML = '<div class="empty-state">No documents yet.</div>';
      return;
    }
    document.getElementById('docList').innerHTML = docs.map(d => `
      <div class="dcard">
        <div class="dcard-title">${d.title}</div>
        <div class="dcard-preview">${d.preview}</div>
        <div class="dcard-foot">
          <span class="dcard-words">${d.words} words</span>
          <button class="del" onclick="deleteDoc(${d.id})">✕</button>
        </div>
      </div>`).join('');
  } catch (_) {}
}

async function deleteDoc(id) {
  try {
    await fetch(`${API}/doc/delete/${id}`, {method:'DELETE'});
    loadDocList();
    checkOllamaStatus();
  } catch (_) {}
}

document.getElementById('ragQuestion').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) askAI();
});

async function askAI() {
  const question = document.getElementById('ragQuestion').value.trim();
  if (!question) return;
  const k = parseInt(document.getElementById('ragK').value, 10);
  const btn = document.getElementById('askBtn');
  btn.disabled = true;
  btn.textContent = 'Thinking…';

  const history = document.getElementById('chatHistory');
  history.innerHTML = '';
  const qDiv = document.createElement('div');
  qDiv.className = 'chat-q';
  qDiv.textContent = question;
  history.appendChild(qDiv);

  const thinkDiv = document.createElement('div');
  thinkDiv.className = 'thinking';
  thinkDiv.innerHTML = '<div class="spinner"></div>Retrieving context & generating answer…';
  history.appendChild(thinkDiv);
  history.scrollTop = history.scrollHeight;

  fetch(API + '/doc/search', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question, k})
  }).then(res => res.json()).then(data => {
    if (data.contexts && data.contexts.length > 0) {
      hitIds = new Set();
      let sx = 0, sy = 0, sw = 0;
      data.contexts.forEach((ctx, i) => {
        const pt = pcaPoints.find(p => p.item.category === 'doc' && ctx.title.startsWith(p.item.metadata));
        if (pt) {
          hitIds.add(pt.item.id);
          const w = 1/(i+1);
          sx += pt.x*w;
          sy += pt.y*w;
          sw += w;
        }
      });
      if (sw > 0) queryPt = {x: sx/sw + (Math.random()-.5)*.015, y: sy/sw + (Math.random()-.5)*.015};
    } else {
      hitIds = new Set();
      const emb16 = textToEmbedding(question);
      fetch(`${API}/search?v=${emb16.join(',')}&k=3&metric=cosine&algo=hnsw`).then(res2 => res2.json()).then(data2 => {
        if (data2.results && data2.results.length > 0) {
          let sx = 0, sy = 0, sw = 0;
          for (let i = 0; i < Math.min(3, data2.results.length); i++) {
            const pt = pcaPoints.find(p => p.item.id === data2.results[i].id);
            if (pt) {
              const w = 1/(i+1);
              sx += pt.x*w;
              sy += pt.y*w;
              sw += w;
            }
          }
          if (sw > 0) queryPt = {x: sx/sw + (Math.random()-.5)*.015, y: sy/sw + (Math.random()-.5)*.015};
        }
      }).catch(() => {});
    }
  }).catch(() => {});

  try {
    const r = await fetch(API + '/doc/ask', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question, k})
    });
    const d = await r.json();
    thinkDiv.remove();
    const aDiv = document.createElement('div');
    aDiv.className = 'chat-a';
    if (d.error) {
      aDiv.innerHTML = `<div class="chat-a-label">ERROR</div><div class="chat-a-text" style="color:var(--red)">${d.error}</div>`;
      history.appendChild(aDiv);
    } else {
      aDiv.innerHTML = `<div class="chat-a-label">🤖 ${d.model||'llm'}</div>` +
        `<div class="chat-a-text" id="typeTarget"></div>` +
        `<div class="chat-ctx"><div class="chat-ctx-label">RETRIEVED CONTEXT (${d.contexts.length} chunks)</div>` +
        d.contexts.map((c,i) => `<span class="ctx-chip" onclick="toggleCtx(${i})">#${i+1} ${c.title} · ${c.distance.toFixed(3)}</span><div class="ctx-expand" id="ctx-${i}">${c.text}</div>`).join('') +
        `</div>`;
      history.appendChild(aDiv);
      const target = aDiv.querySelector('#typeTarget');
      target.classList.add('typing');
      const full = d.answer;
      let i = 0;
      const timer = setInterval(() => {
        if (i >= full.length) {
          clearInterval(timer);
          target.classList.remove('typing');
          return;
        }
        const chunk = full.slice(i, i + 3);
        target.textContent += chunk;
        i += 3;
        history.scrollTop = history.scrollHeight;
      }, 18);
    }
  } catch (e) {
    thinkDiv.remove();
    const err = document.createElement('div');
    err.className = 'chat-a';
    err.innerHTML = '<div class="chat-a-label">ERROR</div><div class="chat-a-text" style="color:var(--red)">Server error — is the backend running?</div>';
    history.appendChild(err);
  }

  document.getElementById('ragQuestion').value = '';
  btn.disabled = false;
  btn.textContent = '🤖 ASK AI';
  history.scrollTop = history.scrollHeight;
}

function toggleCtx(i) {
  const el = document.getElementById('ctx-' + i);
  el.style.display = el.style.display === 'block' ? 'none' : 'block';
}

resize();
drawFrame();
loadItems().then(loadHNSW);
checkOllamaStatus();
