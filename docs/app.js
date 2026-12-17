'use strict';
const $=id=>document.getElementById(id);
const pad=n=>String(n).padStart(2,'0');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
const scenes=[
  ['scarlet','Scarlet macaws','Macaws','YouHQ 015','480 × 268','1920 × 1072',25],
  ['trail','Forest descent','Descent','AIGC 013','960 × 540','3840 × 2160',24],
  ['harbor','Across the harbor','Harbor','Real-World 001','640 × 360','2560 × 1440',30],
  ['alpine','Alpine village','Village','YouHQ 006','480 × 268','1920 × 1072',25],
  ['plates','Market lettering','Market','VideoLQ 041','640 × 480','2560 × 1920',25],
  ['stone','Stone houses','Stonework','YouHQ 024','480 × 268','1920 × 1072',25]
];
const original=document.getElementById('original');
const film=$('film'),hi=$('hi'),low=$('low'),viewer=$('viewer'),stage=$('stage');
let heroIndex=0, sampleIndex=0,heroWanted=!reduce,wantPlay=!reduce,heroVisible=true,compareVisible=false;
let sequenceWanted=!reduce,sequenceVisible=false,frameIndex=0;
if(!reduce)document.body.classList.add('motion');
function icon(button,on,subject){
  button.querySelector('use').setAttribute('href',on?'#pause':'#play');
  button.setAttribute('aria-label',(on?'Pause ':'Play ')+subject);
}
function play(v,on){
  if(on && v.paused)v.play().catch(()=>{});
  if(!on && !v.paused)v.pause();
}
function updatePlayback(){
  const active=!document.hidden&&!document.querySelector('dialog[open]');
  play(film,active&&heroVisible&&heroWanted);play(original,active&&heroVisible&&heroWanted);
  play(hi,active&&compareVisible&&wantPlay);play(low,active&&compareVisible&&wantPlay);
  icon($('hero-play'),heroWanted,'background video');
  icon($('toggle'),wantPlay,'comparison');
  icon($('frame-play'),sequenceWanted,'frame sequence');
}
function picker(id,count,select){
  const group=$(id);
  scenes.slice(0,count).forEach(([slug,name,label],i)=>{
    const btn=document.createElement('button');
    btn.setAttribute('aria-label',name);btn.title=name;
    btn.innerHTML='<img alt="" src="assets/'+slug+'.jpg">'+(id==='hero-picker'?'':'<span>'+label+'</span>');
    btn.onclick=()=>select(i);group.append(btn);
  });
}
function setSelected(id,index){[...$(id).children].forEach((el,i)=>el.setAttribute('aria-pressed',String(i===index)))}
function selectHero(i){
  heroIndex=i;const [slug,title]=scenes[i];
  original.dataset.scene=slug;original.poster='assets/'+slug+'-low.jpg';original.src='assets/'+slug+'-low.mp4';film.dataset.scene=slug;film.poster='assets/'+slug+'.jpg';film.src='assets/'+slug+'.mp4';
  $('scene-name').textContent=title;$('counter').textContent=pad(i+1);
  setSelected('hero-picker',i);updatePlayback();
}
picker('hero-picker',4,selectHero);
original.dataset.scene=film.dataset.scene='scarlet';film.autoplay=false;setSelected('hero-picker',0);
$('hero-play').onclick=()=>{heroWanted=!heroWanted;updatePlayback()};

function clock(t){return pad(Math.floor(t/60))+':'+pad(Math.floor(t%60))}
function showSample(i){
  sampleIndex=i;const [slug,name,,source,input,output]=scenes[i];
  [hi,low].forEach((v,k)=>{
    const file='assets/'+slug+(k?'-low':'');v.pause();v.poster=file+'.jpg';v.src=file+'.mp4';
    v.preload=compareVisible?'auto':'metadata';
  });
  $('sample').textContent=name+'  ·  '+source;
  $('size').textContent=input+'  →  '+output+(i===1||i===2||i===4?'  ·  Scaled preview':'');
  setSelected('sample-picker',i);updatePlayback();
}
showSample(0);
$('splitter').oninput=e=>{const pos=e.target.value;stage.style.setProperty('--pos',pos+'%');e.target.setAttribute('aria-valuetext',pos+'% input')};
$('toggle').onclick=()=>{wantPlay=!wantPlay;updatePlayback()};
$('seek').oninput=e=>{
  if(!isFinite(hi.duration))return;
  const t=Math.min(hi.duration-1/scenes[sampleIndex][6],hi.duration*e.target.value/1000);
  hi.currentTime=low.currentTime=t;
};
$('full').onclick=async()=>{
  if(document.fullscreenElement)return document.exitFullscreen();
  if(viewer.classList.contains('expanded'))return viewer.classList.remove('expanded');
  try{await viewer.requestFullscreen()}catch{viewer.classList.add('expanded')}
};
const progress=document.querySelector('.scene-track i');
function render(){
  if(heroVisible&&film.duration){progress.style.width=(100*film.currentTime/film.duration)+'%';if(original.readyState>=2&&!original.seeking&&Math.abs(film.currentTime-original.currentTime)>.042)original.currentTime=film.currentTime;}
  if(compareVisible&&isFinite(hi.duration)&&hi.duration>0){
    if(low.readyState>=2&&!hi.seeking&&!low.seeking&&Math.abs(low.currentTime-hi.currentTime)>.042)low.currentTime=hi.currentTime;
    const ratio=hi.currentTime/hi.duration;
    $('seek').value=1000*ratio;$('seek').style.setProperty('--pct',100*ratio+'%');
    $('time').textContent=clock(hi.currentTime);$('dur').textContent=clock(hi.duration);
  }
  requestAnimationFrame(render);
}
render();
for(let i=0;i<16;i++){
  const frame=document.createElement('img');frame.src='assets/frames/'+i+'.jpg';frame.alt='';
  $('frames').append(frame);document.querySelector('.ticks').append(document.createElement('i'));
}
function drawFrame(n){
  frameIndex=n;$('fnum').textContent=pad(n);$('frame').value=n;
  $('current').src='assets/frames/'+n+'.jpg';
  $('role').textContent=(n===0||n===15)?'Reference + reconstruction':'Reconstruction';
  for(const node of [$('frames'),document.querySelector('.ticks')])
    [...node.children].forEach((el,i)=>el.classList.toggle('on',i===n));
}
drawFrame(0);
$('frame').oninput=e=>{sequenceWanted=false;drawFrame(+e.target.value);updatePlayback()};
$('frame-play').onclick=()=>{sequenceWanted=!sequenceWanted;updatePlayback()};
setInterval(()=>{if(sequenceVisible&&sequenceWanted&&!document.hidden)drawFrame((frameIndex+1)%16)},420);
const steps=document.querySelectorAll('.steps details');
steps.forEach(el=>el.ontoggle=()=>{if(el.open)steps.forEach(other=>{if(other!==el)other.open=false})});
const observer=new IntersectionObserver(entries=>{
  for(const e of entries){
    if(e.target===viewer)compareVisible=e.isIntersecting;
    if(e.target===$('overview'))heroVisible=e.isIntersecting;
    if(e.target===$('method'))sequenceVisible=e.isIntersecting;
    if(e.target===$('performance')&&e.isIntersecting)e.target.classList.add('seen');
  }
  updatePlayback();
});
[viewer,$('overview'),$('method'),$('performance')].forEach(el=>observer.observe(el));
document.addEventListener('visibilitychange',updatePlayback);
function menu(open){
  $('header').classList.toggle('open',open);$('menu').setAttribute('aria-expanded',String(open));
}
$('menu').onclick=()=>menu(!$('header').classList.contains('open'));
$('header').addEventListener('click',e=>{if(e.target.closest('a'))menu(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){menu(false);viewer.classList.remove('expanded')}});
const links=[...$('nav').children];
function scrollState(){
  $('header').classList.toggle('solid',scrollY>50);
  const active=links.filter(link=>$(link.hash.slice(1)).getBoundingClientRect().top<innerHeight*.42).pop()||links[0];
  links.forEach(link=>link.classList.toggle('active',link===active));
}
addEventListener('scroll',scrollState,{passive:true});scrollState();
const bib="@misc{wang2026relayvsr,\n  title={RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution},\n  author={Xijun Wang and Xin Li and Zirui Lang and Suhang Yao and Haoran Li and Zhibo Chen},\n  year={2026},\n  eprint={2609.37850},\n  archivePrefix={arXiv},\n  primaryClass={cs.CV},\n  url={https://arxiv.org/abs/2609.37850}\n}";
$('cite').onclick=async()=>{
  try{await navigator.clipboard.writeText(bib);$('cite').textContent='Copied';setTimeout(()=>$('cite').textContent='Copy BibTeX',2000)}
  catch{$('citation').textContent=bib;$('citation').hidden=false;const r=document.createRange();r.selectNodeContents($('citation'));getSelection().removeAllRanges();getSelection().addRange(r);$('cite').textContent='Select BibTeX'}
};
const hold=$('hold');
function inputView(show){
  $('overview').classList.toggle('comparing',show);
  hold.querySelector('span').textContent=show?'Original input':'Hold for input';
}
hold.onpointerdown=e=>{if(e.button!==0)return;hold.setPointerCapture(e.pointerId);inputView(true)};
hold.onpointerup=hold.onpointercancel=hold.onlostpointercapture=()=>inputView(false);
hold.onkeydown=e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();inputView(true)}};
hold.onkeyup=hold.onblur=()=>inputView(false);
hold.oncontextmenu=e=>e.preventDefault();
window.addEventListener('blur',()=>inputView(false));
