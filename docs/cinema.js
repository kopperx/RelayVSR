'use strict';
(()=>{
const $=id=>document.getElementById(id);
const q=s=>document.querySelector(s);
const line=$('speedline');
for(let i=0;i<18;i++){
 const bar=document.createElement('i');bar.style.setProperty('--i',i);line.append(bar);
}
if(!reduce){
 const nums=[...document.querySelectorAll('[data-end]')];
 const t0=performance.now()+250;
 function animate(t){
   let p=Math.min(1,Math.max(0,(t-t0)/1350));
   nums.forEach(b=>{let v=b.dataset.end;b.textContent=(Number(v)*(1-(1-p)**4)).toFixed(v.split('.')[1].length)});
   if(p<1)requestAnimationFrame(animate);
 }
 requestAnimationFrame(animate);
}
const reel=$('reel'),theater=$('theater'),big=$('bigfigure');
const startFilm=$('start-film');
function playFilm(){
 reel.play().catch(()=>{if(theater.open&&reel.paused)startFilm.hidden=false});
}
reel.onplay=()=>{startFilm.hidden=true};
startFilm.onclick=()=>{reel.muted=false;playFilm()};
$('watch').onclick=()=>{
 theater.showModal();updatePlayback();document.dispatchEvent(new Event('viewerchange'));
 startFilm.hidden=true;reel.preload='metadata';reel.currentTime=0;playFilm();
};
$('closefilm').onclick=()=>theater.close();
$('closefigure').onclick=()=>big.close();
for(const dialog of [theater,big]){
 dialog.onclose=()=>{reel.pause();updatePlayback();document.dispatchEvent(new Event('viewerchange'))};
 dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
}
function openLinkedFilm(){
 if(location.hash==='#watch-film'&&!theater.open)$('watch').click();
}
theater.addEventListener('close',()=>{
 if(location.hash==='#watch-film')history.replaceState(null,'',location.pathname+location.search);
});
window.addEventListener('hashchange',openLinkedFilm);
openLinkedFilm();
const arch=q('.arch-view'),desc=$('explanation');
const blurbs=[desc.textContent,'The reference generator first adapts to degraded frames in latent space, then learns to reconstruct a reference in one step.','Persistent memory stores endpoint details. Local attention tracks recent frames, so each reconstruction can use both the keyframe references and nearby motion.','VARO uses a reference-quality reward and a video-level reward. The small model stays frozen while the large model learns which references help the complete video.'];
[...$('areas').children].forEach((b,i)=>b.onclick=()=>{setSelected('areas',i);arch.dataset.part=i;desc.textContent=blurbs[i]});
$('enlarge').onclick=arch.onclick=()=>{big.showModal();updatePlayback();document.dispatchEvent(new Event('viewerchange'))};
q('.largeimg img').onclick=e=>e.target.classList.toggle('enlarged');

})();
