'use strict';
(()=>{
const {clips,methods}=window.RELAY;
const cached=new Set(window.LOCAL_FILES);
const labels=['Alpine village','Scarlet macaws','Stone houses','Street market','Falcon','Underwater','Market lettering','Corgi','Portrait','Harbor skyline','Railway bridge','Studio portrait','Forest descent','Street scene','Woodland path','Venice canals','Mountain temple'];
const local={0:'alpine',1:'scarlet',2:'stone',6:'plates',9:'harbor',12:'trail'};
const caption=m=>m==='flashvsr-tiny'?'FlashVSR-Tiny':methods.find(k=>k.id===m).label;
const choose=(el,name,val)=>el.add(new Option(name,val));
const bg=()=>document.hidden||document.querySelector('dialog[open]');
function file(i,m){
 if(i>=14&&cached.has('long/'+i+'-'+m+'.mp4'))return 'assets/long/'+i+'-'+m+'.mp4';
 if(local[i]&&(m==='input'||m==='relayvsr'))return 'assets/'+local[i]+(m==='input'?'-low':'')+'.mp4';
 if(cached.has(i+'-'+m+'.mp4'))return 'assets/compare/'+i+'-'+m+'.mp4';
 return null;
}
const poster=i=>local[i]?'assets/'+local[i]+'.jpg':clips[i].poster;
function button(parent,txt,click){
 const b=document.createElement('button');b.textContent=txt;b.onclick=click;parent.append(b);return b;
}
function press(b,on){b.setAttribute('aria-pressed',String(on))}
const gallery=$('sample-picker'),groups=$('gallery-groups'),message=$('gallery-status');
const groupsData={'Featured':[1,12,9,0,6,2],'Real-world':[9,6,3,4,5,7,8,10,11],'Synthetic':[0,1,2],'AIGC':[12,13]};
const featured=groupsData.Featured;
let galleryId=1;
function galleryClip(i){
 galleryId=i; const c=clips[i],idx=featured.indexOf(i);message.hidden=true;
 for(const v of [hi,low])v.onerror=v.onloadeddata=null;
 if(idx>=0)showSample(idx);
 else{
  sampleIndex=0;
  message.hidden=false;message.textContent='Loading from the video archive…';
  const ready=()=>{if(hi.readyState>=2&&low.readyState>=2)message.hidden=true};
  [hi,low].forEach((v,j)=>{
   v.pause();v.poster=(j?c.inputPoster:c.poster);
   v.onloadeddata=ready;
   v.onerror=()=>{message.hidden=false;message.textContent='Remote video unavailable. ';button(message,'Show a featured clip',()=>galleryGroup('Featured',1))};
   v.src=c.sources[j?'input':'relayvsr'];v.preload='auto';
  });
  $('sample').textContent=labels[i]+' · '+c.group+' '+c.sample;
  $('size').textContent=c.resolution+' · Online preview';updatePlayback();
 }
 $('stage').style.setProperty('--frame-ratio',c.meta.relayvsr.width/c.meta.relayvsr.height);
 [...gallery.children].forEach(b=>press(b,+b.dataset.item===i));
}
function galleryGroup(group,start){
 gallery.replaceChildren();
 for(const b of groups.children)press(b,b.dataset.group===group);
 for(const i of groupsData[group]){
  const b=button(gallery,'',()=>galleryClip(i));b.dataset.item=i;
  const img=new Image();img.src=poster(i);img.alt='';img.loading='lazy';b.append(img);
  const s=document.createElement('span');s.textContent=labels[i];b.append(s);b.title=clips[i].title;
 }
 galleryClip(start??groupsData[group][0]);
}
for(const group of Object.keys(groupsData)){
 const b=button(groups,group,()=>galleryGroup(group));b.dataset.group=group;
}
galleryGroup('Featured',1);
$('seek').oninput=e=>{
 if(!Number.isFinite(hi.duration))return;
 const t=Math.min(hi.duration-1/clips[galleryId].fps,hi.duration*e.target.value/1000);
 hi.currentTime=low.currentTime=t;
};
const decks=[];
class Deck{
 constructor(id,initial,baseline){
  this.host=$(id);this.long=id==='long-form';this.category=clips[initial].category;this.defaults={real:9,synthetic:1,aigc:12,streaming:15};
  this.host.querySelector('.player-slot').append($('deck').content.cloneNode(true));
  const get=s=>this.host.querySelector('.'+s);
  for(const name of ['scene','baseline','deck','picture','pending','running','divider','position','rate','readout','magnify','expand','picks','credit','bookmarks'])this[name]=get(name);
  this.sr=get('result video');this.ref=get('reference video');this.videos=[this.sr,this.ref];
  this.wanted=!reduce;this.visible=false;this.loaded=false;this.active=false;this.frame=0;this.serial=0;this.zoom=1;this.choice=baseline;
  this.groupButtons=[...this.host.querySelectorAll('[data-group]')];
  for(const b of this.groupButtons)b.onclick=()=>this.collection(b.dataset.group);
  this.scene.onchange=()=>this.select(+this.scene.value);
  this.baseline.onchange=()=>{this.choice=this.baseline.value;this.reload(true)};
  this.running.onclick=()=>this.toggle();
  get('previous').onclick=()=>this.seek(this.frame-1);
  get('next').onclick=()=>this.seek(this.frame+1);
  this.divider.oninput=()=>this.picture.style.setProperty('--pos',this.divider.value+'%');
  this.position.oninput=()=>this.seek(Number(this.position.value));
  this.rate.onchange=()=>this.videos.forEach(v=>v.playbackRate=+this.rate.value);
  this.magnify.onclick=()=>this.zoomTo(this.zoom===4?1:this.zoom*2);
  this.modes=[...this.host.querySelectorAll('[data-mode]')];
  for(const b of this.modes)b.onclick=()=>this.mode(b.dataset.mode);
  this.picture.onpointermove=e=>{
   if(this.zoom===1||e.buttons&&e.pointerType==='mouse')return;
   const r=this.picture.getBoundingClientRect();let x=(e.clientX-r.left)/r.width;
   if(this.picture.classList.contains('pair'))x=x>.5?(x-.5)*2:x*2;
   this.origin(x,(e.clientY-r.top)/r.height);
  };
  this.deck.onkeydown=e=>{
   if(e.target!==this.deck)return;
   if(e.code==='Space'){e.preventDefault();this.toggle()}
   if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();this.seek(this.frame+(e.key==='ArrowRight'?1:-1))}
  };
  this.expand.onclick=async()=>{
   if(document.fullscreenElement)return document.exitFullscreen();
   if(this.deck.classList.contains('expanded'))return this.deck.classList.remove('expanded');
   try{await this.deck.requestFullscreen()}catch{this.deck.classList.add('expanded')}
  };
  this.mode('wipe');
  if(this.long){
   get('scenelabel').hidden=true;
   for(const n of [14,15,16]){
    const b=button(get('shots'),'',()=>this.select(n));b.dataset.index=n;
    b.innerHTML='<img src="'+poster(n)+'" alt=""><span><small>SEQ. '+clips[n].sample+'</small>'+labels[n]+'</span>';
   }
   for(const n of [1,250,500,750,1000])button(this.bookmarks,'Frame '+n.toLocaleString('en-US'),()=>this.seek(n-1));
  }
  this.collection(this.category);
  this.observer=new IntersectionObserver(entries=>{
   this.visible=entries[0].isIntersecting;
   if(this.visible&&!this.active){this.active=true;this.load()}
   this.update();
  },{rootMargin:'70px 0px'});
  this.observer.observe(this.deck);
 }
 collection(group){
  this.category=group;
  for(const b of this.groupButtons)press(b,b.dataset.group===group);
  const ids=clips.map((_,i)=>i).filter(i=>clips[i].category===group);
  this.scene.replaceChildren();
  for(const i of ids)choose(this.scene,labels[i]+' · '+clips[i].sample,i);
  this.select(this.defaults[group]);
 }
 select(n){
  this.index=n;this.defaults[this.category]=n;this.scene.value=String(n);
  this.c=clips[n];this.fps=this.c.fps;
  this.picture.style.setProperty('--ratio',this.c.meta.relayvsr.width/this.c.meta.relayvsr.height);
  this.picture.classList.toggle('portrait',this.c.meta.relayvsr.height>this.c.meta.relayvsr.width);
  this.baseline.replaceChildren();this.picks.replaceChildren();
  if(this.long)for(const b of this.host.querySelectorAll('[data-index]'))press(b,+b.dataset.index===n);
  for(const m of methods.filter(m=>m.id!=='relayvsr'&&this.c.sources[m.id])){
   const label=caption(m.id),offline=file(n,m.id)&&file(n,'relayvsr');
   choose(this.baseline,label+(offline?'':' ↗'),m.id);
   const b=button(this.picks,label,()=>{this.choice=m.id;this.reload(true)});
   b.dataset.method=m.id;b.title=offline?'Hosted on this site':'Streams from the video archive';
  }
  if(!this.c.sources[this.choice])this.choice='input';
  this.sr.poster=poster(n);this.zoomTo(1);this.reload(false);
 }
 reload(keep){
  const n=this.index,m=this.choice;
  this.baseline.value=m;this.host.querySelector('.ref-label').textContent=caption(m);
  for(const b of this.picks.children)press(b,b.dataset.method===m);
  this.position.max=this.c.frames-1;
  this.local=!!(file(n,m)&&file(n,'relayvsr'));
  this.credit.querySelector('span').textContent=(this.local?'Web preview':'Video archive')+'  /  '+this.c.frames.toLocaleString('en-US')+' frames  /  '+this.c.resolution+' source'+(this.local&&[6,9,12,14,15,16].includes(n)?'  /  Scaled preview':'');
  this.credit.querySelector('a').href=this.c.sources.relayvsr;
  this.stamp(keep?this.frame:0);
  if(this.active)this.load();
 }
 load(){
  const epoch=++this.serial,n=this.index;
  this.loaded=false;this.wait=false;this.update();clearTimeout(this.timer);
  this.pending.hidden=false;this.pending.textContent='Loading matched frames…';
  const fail=()=>{
   if(this.serial!==epoch||this.loaded)return;
   this.pending.textContent='Could not load this pair. ';
   button(this.pending,'Retry',()=>this.load());
   button(this.pending,'Show default sample',()=>{
    this.choice=this.long?'input':'flashvsr-tiny';this.select(({real:9,synthetic:1,aigc:12,streaming:15})[this.category]);
   });
  };
  const ready=()=>{
   if(epoch!==this.serial||!this.videos.every(v=>v.readyState>=2))return;
   if(!this.loaded){
    this.loaded=true;this.pending.hidden=true;clearTimeout(this.timer);
    this.jump(this.frame);
   }
   this.wait=false;this.update();
  };
  this.videos.forEach((v,k)=>{
   v.pause();v.oncanplay=v.onloadeddata=v.onerror=v.onwaiting=v.onended=null;
   v.removeAttribute('src');v.load();
   const m=k?this.choice:'relayvsr';
   v.preload='auto';v.muted=true;
   v.onerror=fail;v.onloadeddata=v.oncanplay=ready;
   v.onwaiting=()=>{
    if(!this.loaded||!this.wanted||v.seeking)return;
    this.wait=true;this.update();
   };
   v.onended=()=>{if(this.loaded&&this.wanted){this.jump(0);this.update()}};
   v.src=this.local?file(n,m):this.c.sources[m];v.playbackRate=+this.rate.value;
  });
  this.timer=setTimeout(fail,this.local?30000:90000);
 }
 update(){
  const go=this.wanted&&this.visible&&this.loaded&&!this.wait&&!bg();
  for(const v of this.videos)play(v,go);
  icon(this.running,this.wanted,'comparison');
 }
 toggle(){this.wanted=!this.wanted;this.update()}
 stamp(n){
  this.frame=Math.max(0,Math.min(this.c.frames-1,n));this.position.value=this.frame;
  const width=this.long?4:3;
  this.readout.textContent=String(this.frame+1).padStart(width,'0')+' / '+String(this.c.frames).padStart(width,'0');
  this.position.style.setProperty('--progress',100*this.frame/(this.c.frames-1)+'%');
  for(const [j,b] of [...this.bookmarks.children].entries())press(b,this.frame===[0,249,499,749,999][j]);
 }
 jump(n){
  this.stamp(n);
  if(this.loaded)for(const v of this.videos)v.currentTime=Math.min(v.duration-.001,(this.frame+.35)/this.fps);
 }
 seek(n){this.wanted=false;this.update();this.jump(n)}
 mode(name){
  this.picture.classList.toggle('pair',name==='pair');
  for(const b of this.modes)press(b,b.dataset.mode===name);
  this.origin(.5,.5);
 }
 zoomTo(z){
  this.zoom=z;this.magnify.querySelector('span').textContent=z+'×';
  this.picture.style.setProperty('--zoom',z);this.origin(.5,.5);
 }
 origin(x,y){
  this.picture.style.setProperty('--ox',100*Math.max(0,Math.min(x,1))+'%');
  this.picture.style.setProperty('--oy',100*Math.max(0,Math.min(y,1))+'%');
 }
 tick(){
  if(!this.loaded||!this.visible||!this.wanted||this.sr.paused||this.sr.seeking)return;
  const t=this.sr.currentTime;
  if(!this.ref.seeking&&Math.abs(this.ref.currentTime-t)>.8/this.fps)this.ref.currentTime=t;
  const n=Math.floor(t*this.fps);if(n!==this.frame)this.stamp(n);
 }
}
decks.push(new Deck('real-synthetic',9,'flashvsr-tiny'),new Deck('aigc',12,'flashvsr-tiny'),new Deck('long-form',15,'input'));
for(const event of ['visibilitychange','viewerchange','fullscreenchange'])document.addEventListener(event,()=>decks.forEach(d=>d.update()));
document.addEventListener('keydown',e=>{if(e.key==='Escape')for(const d of decks)d.deck.classList.remove('expanded')});
function run(){decks.forEach(d=>d.tick());requestAnimationFrame(run)}run();
if(location.hash&&['#long-form','#comparisons','#method','#aigc','#paper','#performance','#abstract','#paper-results'].includes(location.hash)){
 const el=$(location.hash.slice(1));if(el.tagName==='DETAILS')el.open=true;
 requestAnimationFrame(()=>el.scrollIntoView({behavior:'instant'}));
}
})();
