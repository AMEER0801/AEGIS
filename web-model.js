/* Runs aegis.onnx inside the browser. Loaded after the main script in index.html. */
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
let cal = null, modelReady = false;

setStatus = function(){
  document.getElementById('status').classList.toggle('off', !modelReady);
  document.getElementById('statusText').textContent = modelReady ? 'MODEL ONLINE' : 'LOADING MODEL…';
};

function loadScript(src){
  return new Promise((ok, no)=>{
    const s = document.createElement('script');
    s.src = src; s.onload = ok; s.onerror = ()=>no(new Error('runtime download failed'));
    document.head.appendChild(s);
  });
}

async function loadModel(){
  await loadScript(ORT_URL + 'ort.min.js');
  ort.env.wasm.wasmPaths = ORT_URL;
  ort.env.wasm.numThreads = 1;
  const res = await fetch('calibration.json');
  if(!res.ok) throw new Error('calibration.json missing');
  cal = await res.json();
  const session = await ort.InferenceSession.create('aegis.onnx', {executionProviders:['wasm']});
  modelReady = true; setStatus();
  return session;
}
setStatus();
const modelPromise = loadModel();
modelPromise.catch(e=>{
  console.error(e);
  document.getElementById('statusText').textContent = 'MODEL FAILED';
  toast("Model failed to load: " + e.message);
});

/* same resize as Python (Pillow bilinear) */
function resizeAxis(src, w, h, n, horizontal){
  const len = horizontal ? w : h, lines = horizontal ? h : w;
  const outW = horizontal ? n : w, outH = horizontal ? h : n;
  const scale = len / n, fs = Math.max(scale, 1);
  const out = new Uint8ClampedArray(outW * outH * 4);
  for(let i=0;i<n;i++){
    const center = (i + 0.5) * scale;
    const a = Math.max(0, Math.floor(center - fs + 0.5));
    const b = Math.min(len, Math.floor(center + fs + 0.5));
    const wts = []; let sum = 0;
    for(let k=a;k<b;k++){ const v = Math.max(0, 1 - Math.abs((k - center + 0.5) / fs)); wts.push(v); sum += v; }
    for(let j=0;j<lines;j++){
      let r=0, g=0, bl=0;
      for(let k=a;k<b;k++){
        const p = (horizontal ? j*w + k : k*w + j) * 4, wt = wts[k-a];
        r += src[p]*wt; g += src[p+1]*wt; bl += src[p+2]*wt;
      }
      const q = (horizontal ? j*outW + i : i*outW + j) * 4;
      out[q] = r/sum; out[q+1] = g/sum; out[q+2] = bl/sum; out[q+3] = 255;
    }
  }
  return out;
}

function cropStart(d){
  const half = d/2, f = Math.floor(half);
  return (half - f === 0.5) ? (f % 2 === 0 ? f : f+1) : Math.round(half);
}

function toPng(pixel){
  const c = document.createElement('canvas'); c.width = c.height = 224;
  const g = c.getContext('2d'), img = g.createImageData(224, 224);
  for(let i=0;i<224*224;i++){
    const [r,gr,b] = pixel(i);
    img.data.set([r, gr, b, 255], i*4);
  }
  g.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}

function camTo224(cam){
  const out = new Float32Array(224*224);
  for(let y=0;y<224;y++){
    const sy = Math.max((y+0.5)*7/224 - 0.5, 0), y0 = Math.floor(sy), y1 = Math.min(y0+1, 6), dy = sy-y0;
    for(let x=0;x<224;x++){
      const sx = Math.max((x+0.5)*7/224 - 0.5, 0), x0 = Math.floor(sx), x1 = Math.min(x0+1, 6), dx = sx-x0;
      out[y*224+x] = (cam[y0*7+x0]*(1-dx) + cam[y0*7+x1]*dx)*(1-dy)
                   + (cam[y1*7+x0]*(1-dx) + cam[y1*7+x1]*dx)*dy;
    }
  }
  let mn = Infinity, mx = -Infinity;
  for(const v of out){ if(v<mn) mn=v; if(v>mx) mx=v; }
  return out.map(v => (v-mn)/(mx-mn+1e-8));
}
const jet = v => [3,2,1].map(k => 255*Math.min(1, Math.max(0, 1.5 - Math.abs(4*v - k))));

async function runModel(dataURL){
  const session = await modelPromise;
  const t0 = performance.now();
  const blob = await (await fetch(dataURL)).blob();
  const bmp = await createImageBitmap(blob, {colorSpaceConversion:'none'});
  const W = bmp.width, H = bmp.height;
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', {willReadFrequently:true});
  g.drawImage(bmp, 0, 0);

  const nw = W <= H ? 236 : Math.floor(236*W/H);
  const nh = W <= H ? Math.floor(236*H/W) : 236;
  let px = resizeAxis(g.getImageData(0,0,W,H).data, W, H, nw, true);
  px = resizeAxis(px, nw, H, nh, false);

  const x0 = cropStart(nw-224), y0 = cropStart(nh-224);
  const at = i => ((y0 + Math.floor(i/224))*nw + x0 + i%224) * 4;
  const MEAN = [0.485,0.456,0.406], STD = [0.229,0.224,0.225];
  const input = new Float32Array(3*224*224);
  for(let i=0;i<224*224;i++)
    for(let ch=0;ch<3;ch++)
      input[ch*224*224 + i] = (px[at(i)+ch]/255 - MEAN[ch]) / STD[ch];

  const out = await session.run({image: new ort.Tensor('float32', input, [1,3,224,224])});
  const r = buildResult(Array.from(out.probs.data), Math.round(performance.now()-t0));

  r.review = r.conf < cal.abstain_conf || r.entropy > cal.abstain_entropy;
  r.set = [0,1,2,3].filter(i => r.probs[i] >= 1 - cal.qhat).sort((a,b)=>r.probs[b]-r.probs[a]);
  if(!r.set.length) r.set = [r.idx];

  const fde = out.fde.data, heat = camTo224(out.cam.data.slice(r.idx*49, r.idx*49+49));
  const rgb = i => [px[at(i)], px[at(i)+1], px[at(i)+2]];
  r.images = {
    original: toPng(rgb),
    fde: toPng(i => [0,1,2].map(ch => 255*fde[ch*224*224 + i])),
    gradcam: toPng(i => { const h = jet(heat[i]); return rgb(i).map((v,ch)=>0.55*v + 0.45*h[ch]); })
  };
  const hash = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
  r.sha = [...new Uint8Array(hash)].map(b=>b.toString(16).padStart(2,'0')).join('');
  return r;
}

analyze = async function(){
  if(!currentImageDataURL) return;
  const url = currentImageDataURL;
  const stage = document.getElementById('stage'), btn = document.getElementById('analyzeBtn');
  stage.classList.add('analyzing'); btn.disabled = true;
  if(!modelReady) toast("Loading model (17 MB), please wait…");
  try{
    const r = await runModel(url);
    if(url !== currentImageDataURL) return;
    renderResult(r); logCase(r); updateCharts();
  }catch(e){
    console.error(e); toast("Could not analyse: " + e.message);
  }finally{
    stage.classList.remove('analyzing'); btn.disabled = !currentImageDataURL;
  }
};

/* report: opens a print page, choose "Save as PDF" */
genReport = function(){
  const r = lastCase; if(!r) return;
  const w = window.open('', '_blank');
  if(!w){ toast("Allow pop-ups to open the report."); return; }
  const rows = CLASSES.map((n,i)=>`<tr><td>${n}</td><td>${(r.probs[i]*100).toFixed(1)}%</td></tr>`).join('');
  const pics = [['ORIGINAL','original'],['FDE / HIGH-PASS','fde'],['GRAD-CAM','gradcam']]
    .map(([t,k])=>`<figure><img src="${r.images[k]}" width="200"><figcaption>${t}</figcaption></figure>`).join('');
  w.document.write(`<title>AEGIS_${r.id}</title>
    <body style="font-family:sans-serif;padding:24px">
    <h2>AEGIS — Vehicle Damage Report</h2><p>Case ${r.id} · ${r.time.toLocaleString()}</p>
    <h3>Verdict: ${r.review ? 'NEEDS HUMAN REVIEW' : CLASSES[r.idx]}</h3>
    <p>Confidence ${(r.conf*100).toFixed(1)}% · Entropy ${r.entropy.toFixed(2)}</p>
    <div style="display:flex;gap:12px">${pics}</div>
    <table cellpadding="4">${rows}</table>
    <p>Prediction set (90% coverage on validation data): ${r.set.map(i=>CLASSES[i]).join(', ')}</p>
    <p style="font-size:10px;word-break:break-all">Input SHA-256: ${r.sha}<br>Decision support only, not a certified assessment.</p>`);
  w.document.close();
  setTimeout(()=>w.print(), 500);
};

/* feedback goes to GitHub issues (no server, no photo upload) */
toggleFb = function(){
  const title = `Wrong verdict: model said ${CLASSES[lastCase.idx]} (${(lastCase.conf*100).toFixed(0)}%)`;
  window.open('https://github.com/AMEER0801/AEGIS/issues/new?title=' + encodeURIComponent(title), '_blank');
};

document.querySelectorAll('.feat').forEach(f=>{
  if(f.querySelector('h3').textContent === 'Human feedback')
    f.querySelector('p').textContent = 'Visitors can report a wrong verdict as a GitHub issue. This page does not upload photos.';
});
document.querySelectorAll('.stat').forEach(s=>{
  const label = s.querySelector('span');
  if(label.textContent.startsWith('per image')){ s.querySelector('b').textContent = '0'; label.textContent = 'photos uploaded'; }
});

/* ===== report: same design as the backend PDF ===== */
genReport = function(){
  const r = lastCase; if(!r) return;
  const w = window.open('', '_blank');
  if(!w){ toast("Allow pop-ups to open the report."); return; }
  const d = r.time, p2 = n => String(n).padStart(2,'0');
  const when = `${d.getFullYear()}-${p2(d.getMonth()+1)}-${p2(d.getDate())}T${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  const pics = [['ORIGINAL','original'],['FDE / HIGH-PASS','fde'],['GRAD-CAM','gradcam']]
    .map(([t,k])=>`<figure><img src="${r.images[k]}"><figcaption>${t}</figcaption></figure>`).join('');
  const rows = CLASSES.map((n,i)=>`<div class="row"><span class="n">${n}</span><span class="v">${(r.probs[i]*100).toFixed(1)}%</span><span class="bar" style="width:${(200*r.probs[i]).toFixed(1)}pt"></span></div>`).join('');
  w.document.write(`<!DOCTYPE html><meta charset="UTF-8"><title>AEGIS_${r.id}</title>
<style>
@page{size:A4;margin:0}
*{margin:0;padding:0;box-sizing:border-box;-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{font-family:Helvetica,Arial,sans-serif;background:#525659}
.page{width:595pt;height:841pt;margin:0 auto;background:#fff;position:relative;overflow:hidden}
.head{height:90pt;background:#0b1220;padding:28pt 40pt 0}
.head h1{font-size:13pt;color:#fff}
.head h1 b{font-size:20pt;color:#ffb020;margin-right:8pt}
.head p{font-size:8.5pt;color:#38e0c7;margin-top:8pt}
.body{padding:30pt 40pt 0}
h2{font-size:15pt;color:${r.review ? '#ff5d6c' : '#38e0c7'}}
.sub{font-size:9.5pt;margin-top:6pt}
.pics{display:flex;gap:20pt;margin-top:26pt}
figure{width:158pt} img{width:158pt;height:158pt;display:block}
figcaption{font-size:7.5pt;font-weight:bold;color:#596680;margin-top:5pt}
h3{font-size:10pt;margin:26pt 0 7pt}
.row{display:flex;align-items:center;font-size:9.5pt;height:15pt;padding-left:12pt}
.n{width:118pt} .v{width:40pt;text-align:right;margin-right:10pt}
.bar{height:7pt;background:#38e0c7}
.set{font-size:9.5pt;padding-left:12pt}
.foot{position:absolute;left:40pt;bottom:30pt;font-size:7pt;line-height:12pt;color:#596680}
@media print{body{background:#fff}}
</style>
<div class="page">
  <div class="head"><h1><b>AEGIS</b>Vehicle Damage Inspection Report</h1>
    <p>Case ${r.id} &nbsp;·&nbsp; ${when} &nbsp;·&nbsp; aegis-mnv3-fde v2.4.0</p></div>
  <div class="body">
    <h2>Verdict: ${r.review ? 'NEEDS HUMAN REVIEW' : CLASSES[r.idx]}</h2>
    <p class="sub">Calibrated confidence ${(r.conf*100).toFixed(1)}% &nbsp;·&nbsp; Normalized entropy ${r.entropy.toFixed(2)} &nbsp;·&nbsp; Latency ${r.latency} ms</p>
    <div class="pics">${pics}</div>
    <h3>Class probabilities (temperature-scaled)</h3>${rows}
    <h3>Conformal prediction set — 90% coverage on validation data</h3>
    <p class="set">${r.set.map(i=>CLASSES[i]).join(' · ')} &nbsp; (q-hat = ${cal.qhat.toFixed(3)}, T = ${cal.temperature.toFixed(2)})</p>
  </div>
  <div class="foot">Input SHA-256: ${r.sha}<br>The hash identifies which input image was analysed.<br>
    Auto-generated by AEGIS. Predictions are decision support, not a certified assessment.</div>
</div>`);
  w.document.close();
  Promise.all([...w.document.images].map(i=>i.decode())).then(()=>w.print());
};

/* FDE view: same soft look as the backend version */
const baseRun = runModel;
runModel = async function(url){
  const r = await baseRun(url);
  const img = new Image(); img.src = r.images.fde; await img.decode();
  const c = document.createElement('canvas'); c.width = c.height = 224;
  const g = c.getContext('2d'); g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, 224, 224);
  const MEAN = [0.485,0.456,0.406], STD = [0.229,0.224,0.225];
  for(let i=0;i<px.data.length;i+=4)
    for(let k=0;k<3;k++) px.data[i+k] = px.data[i+k]*STD[k] + 255*MEAN[k];
  g.putImageData(px, 0, 0);
  r.images.fde = c.toDataURL('image/png');
  return r;
};