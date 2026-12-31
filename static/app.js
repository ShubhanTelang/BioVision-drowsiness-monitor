'use strict';
const $ = id => document.getElementById(id);
const state = {ready:false,running:false,busy:false,stream:null,lastResult:null,historyPoll:0,
  interval:240,lastAlarm:0,audio:null,lastCapture:0,raf:0};
const video=$('video'), canvas=$('display'), ctx=canvas.getContext('2d');
const snap=document.createElement('canvas');snap.width=640;snap.height=480;
const snapCtx=snap.getContext('2d',{willReadFrequently:false});
$('dateText').textContent=new Date().toLocaleDateString('en-IN',{day:'2-digit',month:'short',year:'numeric'});

function banner(text){$('setupWarning').hidden=false;$('setupText').textContent=text;}
function clearBanner(){$('setupWarning').hidden=true;}
async function refreshStatus(){
  try{
    const res=await fetch('/api/status');const data=await res.json();state.ready=data.ready;
    $('sideDot').className='dot '+(data.inference_enabled?'good':'bad');
    $('sideStatus').textContent=!data.ready?'Model setup needed':data.inference_verified?'Verified smoke test':data.inference_enabled?'SVM active · experimental':'Model check required';
    $('exportStatus').textContent=data.ready?'LOADED':'NOT EXPORTED';
    const parity=data.parity?.parity || 'unverified';
    $('parityStatus').textContent=parity.replace('_',' ').toUpperCase();
    $('startBtn').disabled=!data.ready;
    if (!data.ready){banner('Your original MATLAB model is included, but Python needs the one-time BioVisionExport.mat file. Read README.md and run the provided MATLAB exporter. '+(data.message||''));
      $('detailHelp').textContent=data.message||'See README.md to export your SVM in MATLAB Online.';
    }else{
      if(parity==='experimental'){
        banner('EXPERIMENTAL: MATLAB HOG and saved SVM match, and 4 reference images classify correctly, but Python image enhancement still differs from MATLAB. Webcam predictions and beep are a prototype, not verified for driver safety.');
      }else if(parity!=='confirmed'){
        banner('Reference comparison failed. Open/closed predictions and alarms are BLOCKED. '+(data.parity?.reason||'Run diagnostics.'));
      }else{clearBanner();}
      $('detailHelp').textContent=`SVM support vectors: ${data.num_support_vectors||'—'} · Feature extractor: ${data.parity?.selected_extractor||'—'} · MATLAB/Python HOG relative error: ${data.parity?.max_hog_relative_error??'N/A'} · Same SVM reference label: ${data.parity?.matlab_svm_labels_match??'N/A'}. ${data.parity?.reason||''}`;
    }
  }catch(err){state.ready=false;$('startBtn').disabled=true;banner('Cannot connect to the Flask server. Start it using python app.py.');}
}

async function initAudio(){
  if(!state.audio){state.audio=new (window.AudioContext || window.webkitAudioContext)();}
  if(state.audio.state==='suspended')await state.audio.resume();
}
function buzzer(){
  if(!$('soundToggle').checked||!state.audio)return;
  const now=performance.now();if(now-state.lastAlarm<1500)return;state.lastAlarm=now;
  try{
    const a=state.audio, osc=a.createOscillator(),gain=a.createGain();
    osc.type='sine';osc.frequency.setValueAtTime(780,a.currentTime);
    osc.frequency.setValueAtTime(650,a.currentTime+.12);
    gain.gain.setValueAtTime(.0001,a.currentTime);
    gain.gain.exponentialRampToValueAtTime(.085,a.currentTime+.025);
    gain.gain.exponentialRampToValueAtTime(.0001,a.currentTime+.22);
    osc.connect(gain);gain.connect(a.destination);osc.start();osc.stop(a.currentTime+.23);
  }catch(e){console.warn('Audio unavailable',e);}
}
function setVerdict(label){
  const card=$('verdictCard');card.classList.remove('open','closed');
  const labelKnown=label==='open'||label==='closed';
  $('eyeStatus').textContent=labelKnown?label.toUpperCase():'—';
  if(label==='open'){
    card.classList.add('open');$('verdictSymbol').textContent='✓';$('verdictTitle').textContent='Eyes open';
    $('verdictDescription').textContent='Driver eye state appears open in this frame window.';
    $('eyeSub').textContent='Eyes detected as open';
  }else if(label==='closed'){
    card.classList.add('closed');$('verdictSymbol').textContent='!';$('verdictTitle').textContent='Eyes closed';
    $('verdictDescription').textContent='Closed-eye classification. Audible notification enabled.';
    $('eyeSub').textContent='Eye-closure notification';buzzer();
  }else if(label==='unverified'){
    $('verdictSymbol').textContent='⚠';$('verdictTitle').textContent='Model not verified';
    $('verdictDescription').textContent='Eye region found, but the numerical reference checks failed. Classification and alarms have been disabled.';
    $('eyeSub').textContent='Reference checks did not pass';
  }else{
    $('verdictSymbol').textContent='◌';$('verdictTitle').textContent='Eye not located';
    $('verdictDescription').textContent='Move into the camera frame and face forward.';
    $('eyeSub').textContent='No usable eye crop';
  }
}
function showPreview(imgId,emptyId,data){
  const image=$(imgId),placeholder=$(emptyId);
  if(data){image.src=data;image.classList.add('visible');placeholder.hidden=true;}
  else{image.removeAttribute('src');image.classList.remove('visible');placeholder.hidden=false;}
}
function onAnalysis(r){
  if(!r.ok){banner(r.error||'Analysis error.');return;}
  state.lastResult=r;
  setVerdict(r.label);
  $('confValue').textContent=r.confidence==null?'—':`${r.confidence.toFixed(1)}%`;
  $('closedValue').textContent=r.totals.closed||0;
  $('latencyValue').textContent=`${r.latency_ms.toFixed(0)} ms`;
  $('frameCounter').textContent=`${r.frames} FRAMES`;
  $('frameInfo').textContent=`${r.w} × ${r.h}  ·  ${r.latency_ms.toFixed(0)} ms`;
  showPreview('enhancedImg','enhancedEmpty',r.enhanced);
  showPreview('processedImg','processedEmpty',r.processed);
  if(performance.now()-state.historyPoll>1200){state.historyPoll=performance.now();refreshHistory();}
}
async function sendBlob(blob, source='camera'){
  if(!blob){state.busy=false;return;}
  state.busy=true;
  try{
    const data=new FormData();data.append('frame',blob,'frame.jpg');data.append('source',source);
    const response=await fetch('/api/analyze',{method:'POST',body:data});
    onAnalysis(await response.json());
  }catch(err){banner(`Camera analysis error: ${err.message}`);}
  finally{state.busy=false;}
}
function render(){
  if(!state.running)return;
  if(video.readyState>=2){
    ctx.drawImage(video,0,0,640,480);
    const r=state.lastResult;
    if(r){
      const sx=640/r.w,sy=480/r.h;
      function drawBox(box,color,width=2){if(!box)return;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.strokeRect(box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy);}
      drawBox(r.face,'#68aefc',2.5);
      drawBox(r.eye,r.label==='closed'?'#ff665c':r.label==='open'?'#38d69d':'#d1ae67',2.5);
      if(r.eye){
        const label=r.label==='closed'?'CLOSED':r.label==='open'?'OPEN':r.label==='unverified'?'MODEL UNVERIFIED':'EYE';
        ctx.font='bold 14px system-ui';
        const x=r.eye[0]*sx,y=Math.max(29,r.eye[1]*sy);
        const tw=ctx.measureText(label).width;
        ctx.fillStyle=r.label==='closed'?'#d7524a':r.label==='open'?'#149b78':'#996a20';ctx.fillRect(x,y-22,tw+18,21);
        ctx.fillStyle='#fff';ctx.fillText(label,x+9,y-7);
      }
    }
  }
  const t=performance.now();
  if(!state.busy && video.readyState>=2 && t-state.lastCapture>=state.interval){
    state.busy=true;state.lastCapture=t;
    snapCtx.drawImage(video,0,0,640,480);
    snap.toBlob(sendBlob,'image/jpeg',.75);
  }
  state.raf=requestAnimationFrame(render);
}
async function startCamera(){
  if(!state.ready)return;
  try{
    await initAudio();
    state.stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:'user',width:{ideal:640},height:{ideal:480},frameRate:{ideal:24,max:30}}});
    video.srcObject=state.stream;await video.play();
    state.running=true;state.lastResult=null;
    $('cameraPlaceholder').hidden=true;
    $('startBtn').disabled=true;$('stopBtn').disabled=false;
    $('livePill').innerHTML='<span class="dot"></span> LIVE';$('livePill').classList.add('live');
    state.raf=requestAnimationFrame(render);
  }catch(e){banner('Cannot open webcam: '+e.message+'. Allow camera access in your browser and use http://127.0.0.1:5000.');}
}
function stopCamera(){
  state.running=false;cancelAnimationFrame(state.raf);
  if(state.stream)state.stream.getTracks().forEach(x=>x.stop());
  state.stream=null;video.srcObject=null;state.lastResult=null;
  $('cameraPlaceholder').hidden=false;
  $('startBtn').disabled=!state.ready;$('stopBtn').disabled=true;
  $('livePill').innerHTML='<span class="dot"></span> IDLE';$('livePill').classList.remove('live');
  $('frameInfo').textContent='640 × 480 · OFFLINE';
}
async function refreshHistory(){
  try{
    const rows=await (await fetch('/api/log')).json();
    $('historyBody').innerHTML=rows.length?rows.slice(0,8).map(e=>`<tr><td>#${e.frame}</td><td>${e.time}</td><td><span class="pill ${e.verdict}">${e.verdict==='no_eye'?'No eye':e.verdict==='unverified'?'Unverified':e.verdict}</span></td><td>${e.confidence==null?'—':e.confidence.toFixed(1)+'%'}</td></tr>`).join(''):
     '<tr><td colspan="4" class="empty-table">Session data will appear here once monitoring starts.</td></tr>';
  }catch(e){console.log(e);}
}
$('startBtn').addEventListener('click',startCamera);
$('stopBtn').addEventListener('click',stopCamera);
$('resetBtn').addEventListener('click',async()=>{
  if(!confirm('Clear this session history and counters?'))return;
  await fetch('/api/reset',{method:'POST'});state.lastResult=null;
  $('closedValue').textContent='0';$('frameCounter').textContent='0 FRAMES';refreshHistory();
});
$('exportBtn').addEventListener('click',()=>{window.location='/api/export';});
$('upload').addEventListener('change',async e=>{
  const file=e.target.files?.[0];if(!file||!state.ready)return;
  await initAudio();
  if(state.running)stopCamera();
  const img=new Image(),url=URL.createObjectURL(file);
  try{
    await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=reject;img.src=url;});
    $('cameraPlaceholder').hidden=true;
    const sf=Math.min(640/img.width,480/img.height);
    ctx.fillStyle='#122033';ctx.fillRect(0,0,640,480);
    const x=(640-img.width*sf)/2,y=(480-img.height*sf)/2;
    ctx.drawImage(img,x,y,img.width*sf,img.height*sf);
    // Analyze the same 640x480 canvas image so returned bounding boxes match.
    snapCtx.drawImage(canvas,0,0);
    const blob=await new Promise(resolve=>snap.toBlob(resolve,'image/jpeg',.90));
    await sendBlob(blob,'upload');
    const r=state.lastResult;
    if(r){
      const sx=640/r.w,sy=480/r.h;
      ctx.strokeStyle=r.label==='closed'?'#ff665c':r.label==='open'?'#35d29b':'#d1ae67';ctx.lineWidth=3;
      if(r.eye)ctx.strokeRect(r.eye[0]*sx,r.eye[1]*sy,r.eye[2]*sx,r.eye[3]*sy);
      if(r.face){ctx.strokeStyle='#68aefc';ctx.strokeRect(r.face[0]*sx,r.face[1]*sy,r.face[2]*sx,r.face[3]*sy);}
    }
    $('frameInfo').textContent='UPLOAD TEST · '+file.name;
  }catch(err){banner(`Unable to read image: ${err.message}`);}finally{URL.revokeObjectURL(url);e.target.value='';}
});
window.addEventListener('beforeunload',stopCamera);
refreshStatus();refreshHistory();
