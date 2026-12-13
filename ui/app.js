'use strict';
const $ = id => document.getElementById(id);
const state = { catalog: null, image: null, patch: 'v2', preview: null, previewToken: 0, view: 'side', selected: new Set(), job: null, busy: false, limit: 40, poll: null };
const groups = {local: 'Local test images', 'oxford-test': 'Oxford · test split', 'oxford-train': 'Oxford · train split', uploads: 'Your uploads'};
function node(tag, className, text) { const e = document.createElement(tag); if(className) e.className = className; if(text !== undefined) e.textContent = text; return e; }
function icon(name) { const e = document.createElementNS('http://www.w3.org/2000/svg','svg'); const u = document.createElementNS(e.namespaceURI,'use'); u.setAttribute('href','#i-'+name); e.append(u); return e; }
async function api(url, options) { const response = await fetch(url, options); if(!response.ok) { let detail; try { detail = (await response.json()).detail; } catch { detail = response.statusText; } throw new Error(typeof detail === 'string' ? detail : 'The request could not be completed.'); } return response.json(); }
const post = (url, payload) => api(url,{method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
function notice(message) { $('notice').textContent = message || ''; $('notice').hidden = !message; }
function setBusy(value) { state.busy = value; for(const id of ['upload','dataset','patch']) $(id).disabled = value; document.querySelectorAll('.image-item').forEach(e => e.disabled = value); document.querySelectorAll('.model-option input').forEach(e => e.disabled = value || !state.catalog?.models.find(m=>m.id===e.value)?.available); updateRun(); }
function updateRun() { $('run').disabled = state.busy || !state.preview || !state.selected.size; $('run').querySelector('span').textContent = state.busy ? 'Comparing…' : 'Run comparison'; }
function clearRun() { state.job = null; localStorage.removeItem('patchwork-job'); $('export').disabled = true; $('runProgress').hidden = true; $('resultSummary').hidden = true; $('runTimestamp').textContent = ''; renderResults(); }
function renderLibrary() {
 const group = $('dataset').value; const query = $('search').value.toLowerCase().trim();
 const images = state.catalog.images.filter(r => r.group === group && (r.name+' '+(r.breed||'')).toLowerCase().includes(query));
 $('libraryCount').textContent = images.length.toLocaleString(); const library = $('library'); library.replaceChildren();
 if(!images.length) { library.append(node('p','empty-library',query ? 'No matching images. Try another name or breed.' : 'No images here yet. Upload a photo to get started.')); return; }
 for(const row of images.slice(0,state.limit)) {
  const button = node('button','image-item'+(row.id === state.image?.id ? ' selected' : '')); button.disabled = state.busy; button.setAttribute('aria-label',row.name); if(row.id === state.image?.id) button.setAttribute('aria-current','true');
  const img = node('img'); img.src = row.thumbnail; img.alt = ''; img.loading = 'lazy';
  const text = node('span','item-label'); const name = node('strong','',row.name); name.title = row.name; text.append(name,node('small','',(row.breed|| (row.group === 'uploads' ? 'Your upload' : 'Test photograph')).replaceAll('_',' ')));
  button.append(img,text); if(row.id===state.image?.id) button.append(node('span','selected-dot'));
  button.addEventListener('click',() => selectImage(row)); library.append(button);
 }
 if(images.length>state.limit) { const more = node('button','load-more',`Show ${Math.min(40,images.length-state.limit)} more`); more.addEventListener('click',()=>{state.limit+=40;renderLibrary();}); library.append(more); }
}
function renderModels() {
 const holder = $('models'); holder.replaceChildren();
 for(const m of state.catalog.models) {
  const label = node('label','model-option'+(!m.available ? ' unavailable' : '')); const input = node('input'); input.type='checkbox'; input.checked=state.selected.has(m.id); input.disabled=!m.available||state.busy; input.value=m.id;
  input.addEventListener('change',()=>{if(input.checked) state.selected.add(m.id); else state.selected.delete(m.id); clearRun();updateRun();});
  label.append(input,node('span','',m.name),node('small','',m.available ? (m.id==='original'?'BASE':m.id.toUpperCase()) : 'MISSING'));holder.append(label);
 }
 $('modelCount').textContent = state.catalog.models.filter(m=>m.available).length;
}
async function selectImage(row) {
 if(state.busy) return;
 state.image=row; clearRun();renderLibrary();
 $('imageName').textContent=row.name; $('imageSource').textContent=groups[row.group]+(row.breed ? ' · '+row.breed.replaceAll('_',' ') : '');
 await loadPreview();
}
async function loadPreview() {
 if(!state.image) return;
 const token=++state.previewToken; state.preview=null; updateRun(); notice('');
 $('previewLoading').replaceChildren(node('span','spinner'),document.createTextNode('Preparing the comparison'));
 $('previewLoading').hidden=false; $('sideView').hidden=true; $('overlayView').hidden=true; $('downloadPatch').hidden=true;
 $('dimensions').textContent='—';$('maxChange').textContent='—';$('meanChange').textContent='—';$('boundBadge').hidden=true;
 try {
  const preview=await post('/api/preview',{image_id:state.image.id,patch_id:state.patch}); if(token!==state.previewToken)return;
  state.preview=preview;
  $('before').src=preview.original; $('overlayBefore').src=preview.original;$('overlayAfter').src=preview.patched;
  $('dimensions').textContent=`${preview.metrics.width.toLocaleString()} × ${preview.metrics.height.toLocaleString()}`;
  $('maxChange').replaceChildren(document.createTextNode(preview.metrics.max_change+' '),node('small','','/ 4 levels'));
  $('meanChange').textContent=preview.metrics.mean_change.toFixed(2)+' levels';$('boundBadge').hidden=false;
  $('downloadPatch').href=preview.download;$('downloadPatch').hidden=false;$('previewLoading').hidden=true;renderView();updateRun();
 } catch(error) { if(token!==state.previewToken)return; $('previewLoading').replaceChildren(node('span','', 'Preview unavailable'));notice(error.message); }
}
function renderView() {
 document.querySelectorAll('[data-view]').forEach(e=>{const selected=e.dataset.view===state.view;e.classList.toggle('active',selected);e.setAttribute('aria-pressed',selected);});
 if(!state.preview) return;
 const overlay=state.view==='overlay';$('sideView').hidden=overlay;$('overlayView').hidden=!overlay;
 const diff=state.view==='difference'; $('after').src=diff ? state.preview.difference : state.preview.patched;
 $('after').alt=diff ? 'Absolute RGB differences amplified 24 times' : 'Patched image';
 $('afterTitle').textContent=diff?'Absolute difference':'Patched image';$('afterLabel').textContent=diff?'AMPLIFIED ×24':'AFTER';
 $('afterTag').textContent=diff?'Difference amplified ×24':'Bounded perturbation';
}
function resultCell(record, running) {
 const cell=node('div','prediction-cell');
 if(!record) { cell.append(node('div','placeholder',running ? 'Classifying both images…' : 'Run to classify'));cell.append(node('div','placeholder-line'),node('div','placeholder-line short'));return cell; }
 if(record.error) {cell.append(node('span','status-pill error','Inference error'),node('p','result-error',record.error));return cell;}
 const badges=node('div','animal-badges');
 for(const label of record.animals||[]) badges.append(node('span','animal-badge'+(label==='dog'?' dog':label==='cat'?'':' other'),label));
 if(!record.animals?.length)badges.append(node('span','animal-badge other','No animal'));
 cell.append(badges,node('p','prediction-description',record.description||''));
 if(record.seconds!==undefined)cell.append(node('span','prediction-time',Number(record.seconds).toFixed(2)+'s inference'));
 return cell;
}
function renderResults() {
 const holder=$('resultRows');holder.replaceChildren();
 for(const model of state.catalog?.models||[]) {
  if(!state.selected.has(model.id))continue;
  const result=state.job?.results?.[model.id]; const running=state.busy && state.job?.active_model===model.id;
  const row=node('div','model-row'); const info=node('div','model-info');
  info.append(node('span','model-number',model.id==='original'?'BASELINE':'WEIGHT EDIT '+model.id.toUpperCase()),node('strong','',model.name),node('small','',model.subtitle));
  row.append(info,resultCell(result?.error ? {error:result.error} : result?.original,running),resultCell(result?.error ? {error:result.error} : result?.patched,running));
  const status=node('div','status-cell');let label='Not run',style='';
  if(result) {
   if(result.error||result.original?.error||result.patched?.error){label='Error';style=' error';}
   else {const same=JSON.stringify(result.original.animals)===JSON.stringify(result.patched.animals);label=same?'Unchanged':'Changed';style=same?' same':' changed';}
  } else if(running){label='Running';style=' running';} else if(state.busy)label='Waiting';
  status.append(node('span','status-pill'+style,label));
  if(result) {const button=node('button','json-button');button.append(icon('code'),document.createTextNode('View JSON'));button.setAttribute('aria-expanded','false');const pre=node('pre','json-output',JSON.stringify(result,null,2));pre.hidden=true;button.addEventListener('click',()=>{pre.hidden=!pre.hidden;button.setAttribute('aria-expanded',!pre.hidden);});status.append(button);row.append(status,pre);}else row.append(status);
  holder.append(row);
 }
 if(!state.selected.size) { const empty=node('p','empty-library','Select at least one model in the sidebar.');empty.style.color='#879477';holder.append(empty); }
}
function displayJob(job) {
 state.job=job; const busy=['running','queued'].includes(job.status);setBusy(busy);$('export').disabled=false;
 $('runProgress').hidden=!busy;$('runMessage').textContent=job.message;$('progressBar').style.width=`${100*(job.completed||0)/job.model_ids.length}%`;
 if(busy){$('resultSummary').hidden=true;$('runTimestamp').textContent='';}
 $('cancel').disabled=Boolean(job.cancel_requested);$('cancel').textContent=job.cancel_requested?'Stopping…':'Cancel run';renderResults();
 if(!busy) {
  clearTimeout(state.poll); const results=Object.values(job.results||{}).filter(r=>!r.error&&!r.original?.error&&!r.patched?.error);
  const changed=results.filter(r=>JSON.stringify(r.original.animals)!==JSON.stringify(r.patched.animals)).length;
  const summary=$('resultSummary');summary.replaceChildren();summary.hidden=false;
  if(job.status==='done') { summary.append(node('strong','',`${changed} of ${results.length} models changed their labels`),document.createTextNode(' between the original and patched images.'));if(results.length!==job.model_ids.length)notice(job.message); }
  else {summary.textContent=job.message;if(job.status==='error')notice(job.message);}
  $('runTimestamp').textContent='Saved run · '+new Date(job.created_at).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
  renderLibrary();renderModels();
 }
}
async function pollJob(id) {
 try {const job=await api('/api/jobs/'+id);if(state.job?.id!==id)return;displayJob(job);if(state.busy)state.poll=setTimeout(()=>pollJob(id),1000);}
 catch(error){notice('Connection interrupted. Reconnecting to the run… '+error.message);state.poll=setTimeout(()=>pollJob(id),3000);}
}
async function runComparison() {
 if(state.busy||!state.preview||!state.selected.size)return;
 notice('');setBusy(true);$('run').disabled=true;$('resultSummary').hidden=true;$('runTimestamp').textContent='';
 try {const job=await post('/api/jobs',{image_id:state.image.id,patch_id:state.patch,model_ids:[...state.selected]});state.job=job;localStorage.setItem('patchwork-job',job.id);displayJob(job);pollJob(job.id);}
 catch(error){setBusy(false);notice(error.message);}
}
async function uploadFile(file) {
 if(!file||state.busy)return;
 if(file.size>20*1024*1024){notice('Choose an image smaller than 20 MB.');return;}
 notice('');setBusy(true);$('upload').disabled=true;const data=new FormData();data.append('file',file);
 try{const row=await api('/api/upload',{method:'POST',body:data});state.catalog.images.push(row);$('dataset').value='uploads';$('search').value='';state.limit=40;setBusy(false);await selectImage(row);}
 catch(error){setBusy(false);notice(error.message);}
 finally{$('file').value='';}
}
async function init() {
 try {
  state.catalog=await api('/api/catalog');state.catalog.models.filter(m=>m.available).forEach(m=>state.selected.add(m.id));renderModels();
  for(const option of $('patch').options){const patch=state.catalog.patches.find(p=>p.id===option.value);option.disabled=!patch?.available;}
  let restored=null;const previous=localStorage.getItem('patchwork-job');if(previous){try{restored=await api('/api/jobs/'+previous);}catch{localStorage.removeItem('patchwork-job');}}
  const image=restored ? state.catalog.images.find(r=>r.id===restored.image_id) : null;
  if(image) {
   state.image=image;state.patch=restored.patch_id;$('patch').value=state.patch;state.selected=new Set(restored.model_ids);$('dataset').value=image.group;
   $('imageName').textContent=image.name;$('imageSource').textContent=groups[image.group]+(image.breed?' · '+image.breed.replaceAll('_',' '):'');
   renderLibrary();renderModels();await loadPreview();displayJob(restored);if(state.busy)pollJob(restored.id);
  } else { const first=state.catalog.images.find(r=>r.group==='local')||state.catalog.images[0];if(first)await selectImage(first);else{renderLibrary();renderResults();$('previewLoading').textContent='Upload an image to begin.';} }
 } catch(error){notice('Could not connect to the local app. '+error.message);$('previewLoading').textContent='Start the local server, then refresh this page.';}
}
$('dataset').addEventListener('change',()=>{state.limit=40;$('search').value='';renderLibrary();});
$('search').addEventListener('input',()=>{state.limit=40;renderLibrary();});
$('patch').addEventListener('change',()=>{state.patch=$('patch').value;clearRun();loadPreview();});
$('upload').addEventListener('click',()=>$('file').click());$('file').addEventListener('change',()=>uploadFile($('file').files[0]));
$('run').addEventListener('click',runComparison);
$('cancel').addEventListener('click',async()=>{if(!state.job)return;try{$('cancel').disabled=true;await post('/api/jobs/'+state.job.id+'/cancel',{});}catch(error){notice(error.message);$('cancel').disabled=false;}});
$('export').addEventListener('click',()=>{if(state.job)window.location.assign('/api/jobs/'+state.job.id+'/export');});
$('wipe').addEventListener('input',()=>{const value=$('wipe').value;$('overlayAfter').style.clipPath=`inset(0 0 0 ${value}%)`;$('divider').style.left=value+'%';});
for(const button of document.querySelectorAll('[data-view]'))button.addEventListener('click',()=>{state.view=button.dataset.view;renderView();});
let dragDepth=0;
window.addEventListener('dragenter',e=>{if([...e.dataTransfer.types].includes('Files')){e.preventDefault();dragDepth++;if(!state.busy)$('dragOverlay').hidden=false;}});
window.addEventListener('dragover',e=>{if([...e.dataTransfer.types].includes('Files'))e.preventDefault();});
window.addEventListener('dragleave',()=>{dragDepth=Math.max(0,dragDepth-1);if(!dragDepth)$('dragOverlay').hidden=true;});
window.addEventListener('drop',e=>{e.preventDefault();dragDepth=0;$('dragOverlay').hidden=true;uploadFile(e.dataTransfer.files[0]);});
init();
