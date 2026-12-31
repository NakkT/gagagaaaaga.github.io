// Runs the six trained networks in the browser and draws them.
// The weights come from build.py, inside the page's "data" block.
{
const $=id=>document.getElementById(id), D=JSON.parse($('data').textContent);
const range=n=>[...Array(n).keys()], clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const pct=p=>p>0&&p<.005?'<1%':Math.round(p*100)+'%', f2=v=>(Math.abs(v)<.005?0:v).toFixed(2).replace('-','−');

// ---- The math, the same as PyTorch does in the Python files
const linear=(W,b,x)=>W.map((row,i)=>{let s=b[i];for(let j=0;j<x.length;j++)s+=row[j]*x[j];return s});
const tanh=x=>x.map(Math.tanh), relu=x=>x.map(v=>Math.max(0,v)), leaky=x=>x.map(v=>v>0?v:.2*v);
const sig=v=>1/(1+Math.exp(-v)), add=(a,b)=>a.map((v,i)=>v+b[i]), top=a=>a.indexOf(Math.max(...a));
const softmax=x=>{const m=Math.max(...x),e=x.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b);return e.map(v=>v/s)};

const feedforward=(P,x)=>{const a=tanh(linear(P[0],P[1],x)),b=tanh(linear(P[2],P[3],a));return[x,a,b,[sig(linear(P[4],P[5],b)[0])]]};
function convolutional(P,img){ // img: 64 values, 0 to 1
  const maps=P[0].map(([k],f)=>range(36).map(c=>{let s=P[1][f];for(let i=0;i<9;i++)s+=k[i/3|0][i%3]*img[((c/6|0)+(i/3|0))*8+c%6+i%3];return s}));
  const pools=maps.map(m=>range(9).map(c=>Math.max(0,...[0,1,6,7].map(o=>m[(c/3|0)*12+(c%3)*2+o]))));
  return{maps,pools,chances:softmax(linear(P[2],P[3],pools.flat()))};
}
function recurrent(W,ids,wipeAt=-1){
  let h=Array(24).fill(0);
  return ids.map((id,t)=>{
    if(t===wipeAt)h=Array(24).fill(0);
    const x=range(27).map(i=>+(i===id));
    h=tanh(add(linear(W['read.weight'],W['read.bias'],x),linear(W['remember.weight'],W['remember.bias'],h)));
    return{memory:h,chances:softmax(linear(W['predict.weight'],W['predict.bias'],h))};
  });
}
const encode=(P,x)=>linear(P[2],P[3],tanh(linear(P[0],P[1],x)));
const decode=(P,c)=>linear(P[6],P[7],tanh(linear(P[4],P[5],c))).map(sig);
const generate=(P,z)=>linear(P[4],P[5],tanh(linear(P[2],P[3],tanh(linear(P[0],P[1],z)))));
const detect=(P,x)=>sig(linear(P[10],P[11],leaky(linear(P[8],P[9],leaky(linear(P[6],P[7],x)))))[0]);
function transformer(W,ids){
  const L=(n,x)=>linear(W[n+'.weight'],W[n+'.bias'],x);
  const x=ids.map((id,i)=>add(W['word.weight'][id],W['place.weight'][i]));
  const q=x.map(r=>L('attend.query',r)),k=x.map(r=>L('attend.key',r)),v=x.map(r=>L('attend.value',r));
  const weights=q.map(a=>softmax(k.map(b=>a.reduce((s,n,i)=>s+n*b[i],0)/4)));
  const y=x.map((r,i)=>r.map((n,d)=>n+weights[i].reduce((s,w,j)=>s+w*v[j][d],0)));
  const z=y.map(r=>add(r,L('think.2',relu(L('think.0',r)))));
  return{embedded:x,weights,chances:softmax(L('answer',z.at(-1)))};
}

// ---- Drawing helpers
const heat=(v,max=1)=>`color-mix(in srgb,var(--${v<0?'neg':'pos'}) ${Math.round(clamp(Math.abs(v)/max,0,1)*100)}%,var(--bg))`;
const gray=v=>`color-mix(in srgb,var(--ink) ${Math.round(clamp(v,0,1)*100)}%,var(--bg))`;
const cells=(vals,cols,x,y,s,color,more='')=>vals.map((v,i)=>`<rect x="${x+i%cols*s}" y="${y+(i/cols|0)*s}" width="${s}" height="${s}" style="fill:${color(v)};stroke:var(--line);stroke-width:.7" data-i="${i}" ${more}/>`).join('');
const text=(x,y,s,c='')=>`<text x="${x}" y="${y}" class="${c}">${esc(s)}</text>`;
const arrow=(d,c='',id='ah')=>`<path class="wire ${c}" d="${d}" marker-end="url(#${id})"/>`;
const svg=(w,h,label,body)=>`<svg viewBox="0 0 ${w} ${h}" role="group" aria-label="${esc(label)}"><defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 8 4 0 8Z" class="full"/></marker></defs>${body}</svg>`;
const bars=rows=>{const m=Math.max(...rows.map(r=>r[1]));return rows.map(([n,p])=>`<div class="bar ${p===m?'top':''}"><div>${esc(n)}</div><span style="width:${(p*100).toFixed(1)}%"></span><em>${pct(p)}</em></div>`).join('')};
const shades=el=>{ // the theme's colors as numbers, for the canvas
  const c=document.createElement('canvas').getContext('2d',{willReadFrequently:true}),s=document.createElement('i');el.append(s);
  const get=n=>{s.style.color=`var(--${n})`;c.fillStyle=getComputedStyle(s).color;c.fillRect(0,0,1,1);return[...c.getImageData(0,0,1,1).data]};
  const out=Object.fromEntries(['bg','ink','pos','neg'].map(n=>[n,get(n)]));s.remove();return out};
function paint(canvas,n,color){ // color(column,row) gives [name, amount]
  const S=shades(canvas.parentNode),g=canvas.getContext('2d');canvas.width=canvas.height=n;
  const im=g.createImageData(n,n);
  for(let i=0;i<n*n;i++){const[k,a]=color((i%n+.5)/n,((i/n|0)+.5)/n);for(let c=0;c<3;c++)im.data[i*4+c]=S.bg[c]+(S[k][c]-S.bg[c])*a;im.data[i*4+3]=255}
  g.putImageData(im,0,0);
}
function plot(id,label){ // a square with a canvas behind an SVG of 400 by 400
  $(id).innerHTML=`<canvas aria-hidden="true"></canvas><svg viewBox="0 0 400 400" role="img" aria-label="${esc(label)}"><g></g></svg><div class="ring grab"></div>`;
  const s=$(id).querySelector('svg');return{box:$(id),canvas:$(id).firstChild,back:s.firstChild,ring:$(id).lastChild};
}
function drag(el,fn){ // reports positions from 0 to 1. A touch must start on the ring; a tap jumps.
  let on=false;
  const at=e=>{const r=el.getBoundingClientRect();fn(clamp((e.clientX-r.left)/r.width,0,1),clamp((e.clientY-r.top)/r.height,0,1))};
  el.addEventListener('pointerdown',e=>{if(e.pointerType==='mouse'||e.target.closest('.grab')){on=true;el.setPointerCapture(e.pointerId);at(e);e.preventDefault()}});
  el.addEventListener('pointermove',e=>{if(on)at(e)});
  for(const n of['pointerup','pointercancel'])el.addEventListener(n,()=>on=false);
  el.addEventListener('click',at);
}
const ring=(map,x,y)=>{map.ring.style.left=x/4+'%';map.ring.style.top=y/4+'%'}; // x and y from 0 to 400
const setRange=(id,v)=>{$(id).value=v;$(id+'-o').textContent=f2(v)};
const press=(box,i)=>[...$(box).children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
const redraw=[]; // called again when the theme changes

function curve(id,series,xs,unit){ // loss chart: series is a list of [name, values, color]
  const el=$(id),W=()=>Math.max(260,el.clientWidth),H=170,B=140,n=series[0][1].length,max=Math.max(...series.flatMap(s=>s[1]))*1.05;
  let mark=null,hover=null;
  function draw(){
    const w=W(),right=series.length>1?92:14,X=i=>36+(w-36-right)*i/(n-1),Y=v=>B-(B-8)*v/max,i=hover??mark;
    let s=`<path d="M36 ${B}H${w-right}M36 8H${w-right}" style="stroke:var(--line)"/>`+text(30,B+4,'0','e s')+text(30,13,max.toPrecision(max<.1?1:2),'e s')+text(36,B+20,xs(0),'s')+text(w-right,B+20,xs(n-1)+' '+unit,'e s');
    const ends=series.map(d=>Y(d[1].at(-1)));if(ends.length>1&&Math.abs(ends[0]-ends[1])<16){const m=(ends[0]+ends[1])/2,k=ends[0]<ends[1]?-8:8;ends[0]=m+k;ends[1]=m-k}
    series.forEach(([name,v,c],k)=>{
      s+=`<path d="M${v.map((y,j)=>X(j).toFixed(1)+' '+Y(y).toFixed(1)).join('L')}" style="fill:none;stroke:var(--${c});stroke-width:2;stroke-linejoin:round"/>`;
      if(name)s+=text(w-right+8,ends[k]+4,name);
      if(i!==null)s+=`<circle cx="${X(i)}" cy="${Y(v[i])}" r="5" style="fill:var(--${c});stroke:var(--bg);stroke-width:2"/>`});
    if(i!==null){const t=`${unit.replace(/s$/,'')} ${xs(i)}: ${series.map(d=>(d[0]?d[0].toLowerCase()+' ':'')+d[1][i].toFixed(3)).join(', ')}`,x=X(i),right2=x>w/2;
      s+=`<path d="M${x} 8V${B}" style="stroke:var(--ink);stroke-dasharray:2 3"/><g style="paint-order:stroke;stroke:var(--bg);stroke-width:5">${text(clamp(right2?x-8:x+8,right2?250:0,w),2,t,right2?'e b':'b')}</g>`}
    el.innerHTML=`<svg viewBox="0 0 ${w} ${H}" role="img" aria-label="Loss falls from ${series[0][1][0]} to ${series[0][1].at(-1)}">${s}</svg>`;
  }
  const move=e=>{const w=W(),right=series.length>1?92:14,r=el.getBoundingClientRect();hover=clamp(Math.round((e.clientX-r.left-36)/(w-36-right)*(n-1)),0,n-1);draw()};
  el.addEventListener('pointermove',move);el.addEventListener('pointerdown',move);el.addEventListener('pointerleave',()=>{hover=null;draw()});
  new ResizeObserver(draw).observe(el);
  return i=>{mark=i;draw()};
}
function player(button,slider,show){ // plays a training slider from the start
  let timer=0;const b=$(button),s=$(slider),stop=()=>{clearInterval(timer);timer=0;b.textContent='Play training'};
  b.addEventListener('click',()=>{
    if(timer)return stop();
    if(+s.value===+s.max)s.value=0;
    show();b.textContent='Pause';
    timer=setInterval(()=>{s.value=+s.value+1;show();if(+s.value===+s.max)stop()},350);
  });
  s.addEventListener('input',()=>{stop();show()});
}
const picture=s=>[...s].map(c=>(c.charCodeAt(0)-97)/16);

// ---- 1. Feedforward
{
  const F=D.feedforward,map=plot('ff-map','Map of the answers, with 400 practice dots'),mark=curve('ff-curve',[['',F.losses,'pos']],i=>i,'steps');
  $('ff-step').max=F.steps.length-1;$('ff-step').value=F.steps.length-1;
  const xs=[30,155,280,385],Y=(n,i)=>150+(i-(n-1)/2)*(n>4?56:62);
  map.back.innerHTML=F.points.map(([x,y],i)=>`<circle cx="${200+x*200}" cy="${200-y*200}" r="4" style="fill:var(--${F.labels[i]?'pos':'neg'});stroke:var(--bg);stroke-width:1.2"/>`).join('');
  let shaded='';
  function show(force){
    const k=+$('ff-step').value,P=F.snapshots[k],x=+$('ff-x').value,y=+$('ff-y').value,L=feedforward(P,[x,y]),p=L[3][0];
    $('ff-step-o').textContent=F.steps[k];setRange('ff-x',x);setRange('ff-y',y);
    let s='<g data-g="weights">';
    [P[0],P[2],P[4]].forEach((W,l)=>W.forEach((row,j)=>row.forEach((w,i)=>{s+=`<path d="M${xs[l]} ${Y(row.length,i)}L${xs[l+1]} ${Y(W.length,j)}" style="stroke:var(--${w<0?'neg':'pos'});stroke-width:${clamp(Math.abs(w)*1.1,.4,7).toFixed(1)}"><title>Weight ${w}</title></path>`})));
    s+='</g>';
    L.forEach((v,l)=>{s+=`<g data-g="${['input','hidden','hidden','output'][l]}">`+v.map((a,i)=>`<circle cx="${xs[l]}" cy="${Y(v.length,i)}" r="21" style="fill:${l===3?heat(a*2-1,1.6):heat(a,1.6)};stroke:var(--ink);stroke-width:2"/>`+text(xs[l],Y(v.length,i)+4.5,f2(a),'m b')).join('')+'</g>'});
    s+=text(xs[0],150-31-28,'x','m')+text(xs[0],150+31+36,'y','m')+text(xs[0],318,'Input','m s')+text((xs[1]+xs[2])/2,318,'Two hidden layers','m s')+text(xs[3],318,'Output','m s');
    $('ff-net').innerHTML=svg(420,326,'Network with 2 inputs, 5 and 4 hidden neurons and 1 output',s);
    if(shaded!==k||force===true){shaded=k;paint(map.canvas,60,(u,v)=>{const q=feedforward(P,[u*2-1,1-v*2])[3][0];return[q>.5?'pos':'neg',Math.abs(q-.5)*.75]})}
    ring(map,200+x*200,200-y*200);
    const truth=x*x+y*y<.45,right=p>.5===truth;
    $('ff-say').textContent=`The network gives a ${pct(p)} chance that this dot is inside the circle. It is ${truth?'inside':'outside'}, so that is ${right?'right':'wrong'}.${k?'':' At step 0 the weights are still random.'}`;
    mark(F.steps[k]);
  }
  drag(map.box,(u,v)=>{$('ff-x').value=u*2-1;$('ff-y').value=1-v*2;show()});
  for(const id of['ff-x','ff-y'])$(id).addEventListener('input',show);
  player('ff-play','ff-step',show);show();redraw.push(()=>show(true));
}

// ---- 2. Convolutional
{
  const C=D.convolutional,P=C.weights,first=range(10).map(d=>C.digits.indexOf(d));
  curve('cnn-curve',[['',C.losses,'pos']],i=>i+1,'rounds');
  let img=picture(C.pictures[first[3]]),filter=0,spot=14,loaded=3,pen=false;
  $('cnn-digits').innerHTML=range(10).map(d=>`<button type="button">${d}</button>`).join('');
  function show(){
    const R=convolutional(P,img),K=P[0][filter][0].flat(),m=R.maps[filter],big=Math.max(...R.maps.flat().map(Math.abs),.01),kmax=Math.max(...K.map(Math.abs)),r=spot/6|0,c=spot%6;
    const px=2+c*20,py=24+r*20,v=m[spot],mx=296+c*20,my=24+r*20;
    let s=`<g data-g="input">${text(2,14,'Picture (draw here)','s')}${cells(img,8,2,24,20,gray)}</g>`;
    s+=`<g data-g="conv">${text(228,58,'Filter '+(filter+1),'m s')}${cells(K,3,201,66,18,v=>heat(v,kmax),'pointer-events="none"')}<path class="wire" d="M${px+60} ${py}L201 66M${px+60} ${py+60}L201 120M255 93L${mx} ${my+10}" style="stroke-width:1;pointer-events:none"/><rect x="${px}" y="${py}" width="60" height="60" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/></g>`;
    s+=`<g data-g="map">${text(296,14,'Feature map','s')}<g id="cnn-map" style="cursor:pointer">${cells(m.map(v=>Math.max(0,v)),6,296,24,20,v=>heat(v,big))}</g><rect x="${mx}" y="${my}" width="20" height="20" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/>${text(296,164,'Result here: '+f2(v),'b')}${text(296,181,v<0?'ReLU makes it 0':'ReLU keeps it','s')}</g>`;
    s+=`<g data-g="pool">${text(2,216,'All 8 filters after pooling. Click one to use it above.','s')}${R.pools.map((p,f)=>`<g role="button" tabindex="0" data-f="${f}" aria-pressed="${f===filter}" aria-label="Filter ${f+1}" style="cursor:pointer">${cells(p,3,2+f*53,226,14,v=>heat(v,big))}<rect x="${2+f*53}" y="226" width="42" height="42" style="fill:none;stroke:var(--${f===filter?'sign':'ink'});stroke-width:${f===filter?4:1.5}"/>${text(23+f*53,285,f+1,'m')}</g>`).join('')}</g>`;
    s+=`<g data-g="output">${arrow('M210 294V316')}${text(222,312,'72 clues become 10 scores')}</g>`;
    $('cnn-net').innerHTML=svg(420,322,'A picture, a 3 by 3 filter and its feature map',s);
    $('cnn-bars').innerHTML=bars(R.chances.map((p,d)=>[d,p]));
    press('cnn-digits',loaded);
    const g=top(R.chances),blank=!img.some(Boolean);
    const an=d=>(d===8?'an ':'a ')+d;
    $('cnn-say').textContent=blank?'The picture is empty, yet the network still names a digit. It has no way to say "nothing here".':`It says this is ${an(g)}, with ${pct(R.chances[g])} certainty.${loaded>=0?(g===loaded?' That is right.':` The person who wrote it meant ${an(loaded)}.`):''}`;
  }
  const net=$('cnn-net'),pad=$('cnn-pad');
  const draw=e=>{const r=pad.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*8,y=(e.clientY-r.top)/r.height*8,off=$('cnn-erase').checked;
    if(x<-1||y<-1||x>9||y>9)return;
    img=img.map((v,i)=>{const d=Math.hypot(i%8+.5-x,(i/8|0)+.5-y),a=clamp(1.35-d,0,1);return off?(d<.8?0:v):Math.max(v,Math.round(a*16)/16)});loaded=-1;show()};
  pad.addEventListener('pointerdown',e=>{pen=true;pad.setPointerCapture(e.pointerId);draw(e);e.preventDefault()});
  pad.addEventListener('pointermove',e=>{if(pen)draw(e)});
  net.addEventListener('pointermove',e=>{const t=e.target.closest('#cnn-map rect');if(t&&+t.dataset.i!==spot){spot=+t.dataset.i;show()}});
  for(const n of['pointerup','pointercancel'])pad.addEventListener(n,()=>pen=false);
  net.addEventListener('click',e=>{const t=e.target.closest('#cnn-map rect'),f=e.target.closest('[data-f]');if(t)spot=+t.dataset.i;if(f)filter=+f.dataset.f;if(t||f)show();if(f)net.querySelector(`[data-f="${filter}"]`).focus({preventScroll:true})});
  $('cnn-digits').addEventListener('click',e=>{const i=[...$('cnn-digits').children].indexOf(e.target);if(i>=0){img=picture(C.pictures[first[i]]);loaded=i;show()}});
  $('cnn-clear').addEventListener('click',()=>{img=Array(64).fill(0);loaded=-1;show()});
  show();
}

// ---- 3. Recurrent
{
  const R=D.recurrent,abc='.abcdefghijklmnopqrstuvwxyz',name=i=>i?abc[i]:'end';
  curve('rnn-curve',[['',R.losses,'pos']],i=>i+1,'rounds');
  let step=1,focus=false;
  function show(){
    const word=$('rnn-text').value,n=word.length;step=clamp(step,0,Math.max(0,n-1));
    const wipe=$('rnn-wipe').checked&&step>0,out=recurrent(R.weights,[...word].map(c=>abc.indexOf(c)),wipe?step:-1),w=Math.max(420,n*62+20);
    let a='',mem='',loop='',pre='';
    out.forEach((o,t)=>{const x=34+t*62,g=top(o.chances),me=t===step;
      a+=`<g role="button" tabindex="0" data-t="${t}" aria-pressed="${me}" aria-label="Letter ${t+1}, ${word[t]}" style="cursor:pointer"><rect x="${x-19}" y="226" width="38" height="38" class="${me?'full':'box'}" style="stroke:var(--ink);stroke-width:2"/>${text(x,251,word[t],'m b '+(me?'inv':''))}</g>${arrow(`M${x} 226V202`)}`;
      mem+=`<g data-t="${t}" style="cursor:pointer">${cells(o.memory,4,x-18,144,9,v=>heat(v))}<rect x="${x-18}" y="144" width="36" height="54" style="fill:none;stroke:var(--${me?'sign':'ink'});stroke-width:${me?4:1.5}"/></g>`;
      if(t){const cut=wipe&&t===step;loop+=cut?`<path class="wire" d="M${x-42} 171H${x-34}" /><path class="wire" d="M${x-35} 164l10 14m0-14l-10 14" style="stroke:var(--sign);stroke-width:3"/>`:arrow(`M${x-43} 171H${x-20}`)}
      pre+=arrow(`M${x} 143V106`)+text(x,82,name(g),'m b')+text(x,98,pct(o.chances[g]),'m s')});
    $('rnn-net').innerHTML=n?svg(w,300,'The network unrolled over '+n+' letters',text(14,54,'Best guess for the next letter','s')+`<g data-g="output">${pre}</g><g data-g="memory">${mem}</g><g data-g="loop">${loop}</g><g data-g="input">${a}${text(14,288,'Letters read so far. Click one.','s')}</g>`):'';
    if(n)$('rnn-net').firstChild.style.minWidth=n>6?n*52+'px':'';
    if(focus){focus=false;$('rnn-net').querySelector(`[role=button][data-t="${step}"]`)?.focus({preventScroll:true})}
    const p=n?out[step].chances:null,best=p?p.map((v,i)=>[name(i),v]).sort((x,y)=>y[1]-x[1]).slice(0,8):[];
    const so=word.slice(0,step+1),fits=R.words.filter(x=>x.startsWith(so));
    $('rnn-cap').textContent=n?`Graph: chance of each letter after "${wipe?word[step]:so}"`:'Graph: chance of each next letter';
    $('rnn-bars').innerHTML=p?bars(best):'';
    $('rnn-add').disabled=!n||n>9||!top(out.at(-1).chances);
    $('rnn-say').textContent=!n?'Type a letter to start.':wipe?`With its memory wiped, the network knows only the letter "${word[step]}" and has forgotten "${word.slice(0,step)}".`:fits.length?`Words it learned that start with "${so}": ${fits.slice(0,4).join(', ')}${fits.length>4?' and more':''}.`:`None of its 19 words starts with "${so}", so this guess is a shot in the dark.`;
  }
  $('rnn-text').addEventListener('input',e=>{const t=e.target,c=t.value.toLowerCase().replace(/[^a-z]/g,'').slice(0,10);if(c!==t.value)t.value=c;step=c.length-1;show()});
  $('rnn-wipe').addEventListener('change',show);
  $('rnn-add').addEventListener('click',()=>{const t=$('rnn-text'),o=recurrent(R.weights,[...t.value].map(c=>abc.indexOf(c)),$('rnn-wipe').checked&&step>0?step:-1);t.value+=abc[top(o.at(-1).chances)];step=t.value.length-1;show()});
  $('rnn-net').addEventListener('click',e=>{const t=e.target.closest('[data-t]');if(t){step=+t.dataset.t;focus=true;show()}});
  show();
}

// ---- 4. Autoencoder
{
  const A=D.autoencoder,P=A.weights,pics=A.pictures.map(picture),codes=pics.map(p=>encode(P,p)),map=plot('ae-map','Map of 397 scans, each shown as its digit');
  curve('ae-curve',[['',A.losses,'pos']],i=>i+1,'rounds');
  const lo=[0,1].map(d=>Math.min(...codes.map(c=>c[d]))),hi=[0,1].map(d=>Math.max(...codes.map(c=>c[d]))),span=lo.map((l,d)=>(hi[d]-l)*1.1),base=lo.map((l,d)=>l-(hi[d]-l)*.05);
  const X=c=>(c[0]-base[0])/span[0]*400,Y=c=>400-(c[1]-base[1])/span[1]*400;
  ['ae-a','ae-b'].forEach((id,d)=>{$(id).min=base[d].toFixed(2);$(id).max=(base[d]+span[d]).toFixed(2)});
  let pick=A.digits.indexOf(0),code=codes[pick],moved=false;
  $('ae-digits').innerHTML=range(10).map(d=>`<button type="button">${d}</button>`).join('');
  const labels=()=>{map.back.innerHTML=`<rect width="400" height="400" style="fill:var(--wash)"/>`+codes.map((c,i)=>{const me=A.digits[i]===A.digits[pick];return[me,`<text x="${X(c).toFixed(1)}" y="${(Y(c)+4).toFixed(1)}" class="m ${me?'b':'s'}" style="${me?'fill:var(--sign);font-size:15px':'font-size:11px'}">${A.digits[i]}</text>`]}).sort((a,b)=>a[0]-b[0]).map(x=>x[1]).join('')};
  function show(){
    const out=decode(P,code),img=pics[pick],err=img.reduce((s,v,i)=>s+(v-out[i])**2,0)/64;
    let s=`<g data-g="input" ${moved?'opacity=".35"':''}>${text(2,42,'Original','s')}${cells(img,8,2,52,14,gray)}</g>`;
    s+=`<g data-g="encoder"><path class="box" d="M122 52 176 92V124L122 164Z"/>${text(147,42,'Encoder','m s')}</g>`;
    s+=`<g data-g="code">${text(210,42,'Code','m s')}${code.map((v,i)=>`<rect x="183" y="${76+i*32}" width="54" height="32" style="fill:${heat(v,Math.max(...hi,...lo.map(Math.abs))*1.6)};stroke:var(--ink);stroke-width:2"/>`+text(210,97+i*32,f2(v),'m b')).join('')}</g>`;
    s+=`<g data-g="decoder"><path class="box" d="M298 52 244 92V124L298 164Z"/>${text(273,42,'Decoder','m s')}</g>`;
    s+=`<g data-g="output">${text(306,42,'Copy','s')}${cells(out,8,306,52,14,gray)}</g>`;
    s+=text(58,190,'64 numbers','m s')+text(210,190,'2 numbers','m s')+text(362,190,'64 numbers','m s');
    $('ae-net').innerHTML=svg(420,200,'A picture is squeezed into 2 numbers and rebuilt',s);
    setRange('ae-a',code[0]);setRange('ae-b',code[1]);ring(map,X(code),Y(code));press('ae-digits',A.digits[pick]);
    $('ae-say').textContent=moved?'You moved the code by hand, so the encoder is out of the picture. The decoder draws whatever this place on the map means to it.':`A scan of ${A.digits[pick]===8?'an':'a'} ${A.digits[pick]} it had never seen. A pixel of the copy is typically off by about ${pct(Math.sqrt(err))} of full brightness.`;
  }
  const load=i=>{pick=i;code=codes[i];moved=false;labels();show()};
  const turn=Array(10).fill(0);
  $('ae-digits').addEventListener('click',e=>{const d=[...$('ae-digits').children].indexOf(e.target);if(d<0)return;const all=range(A.digits.length).filter(i=>A.digits[i]===d);load(all[turn[d]++%all.length])});
  drag(map.box,(u,v)=>{code=[base[0]+u*span[0],base[1]+(1-v)*span[1]];moved=true;show()});
  for(const id of['ae-a','ae-b'])$(id).addEventListener('input',()=>{code=[+$('ae-a').value,+$('ae-b').value];moved=true;show()});
  turn[0]=1;load(pick);
}

// ---- 5. GAN
{
  const G=D.gan,map=plot('gan-map','Real dots on a ring and fake dots from the generator'),n=G.snapshots.length,mark=curve('gan-curve',[['Forger',G.g,'neg'],['Detective',G.d,'pos']],i=>(i*200).toLocaleString('en'),'steps');
  let seed=7;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647},gauss=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
  const noise=range(220).map(()=>[gauss(),gauss()]),real=range(220).map(()=>{const a=rnd()*2*Math.PI;return[Math.cos(a)+gauss()*.05,Math.sin(a)+gauss()*.05]});
  const X=x=>200+x*125,Y=y=>200-y*125,dots=(a,c)=>a.map(([x,y])=>`<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="4" style="fill:var(--${c});stroke:var(--bg);stroke-width:1.2"/>`).join('');
  $('gan-step').max=n-1;$('gan-step').value=n-1;let shaded='';
  function show(force){
    const k=+$('gan-step').value,P=G.snapshots[k],z=[+$('gan-a').value,+$('gan-b').value],f=generate(P,z),p=detect(P,f),step=(k*200).toLocaleString('en');
    $('gan-step-o').textContent=step;setRange('gan-a',z[0]);setRange('gan-b',z[1]);
    if(shaded!==k||force===true){shaded=k;
      paint(map.canvas,60,(u,v)=>['ink',detect(P,[(u*400-200)/125,(200-v*400)/125])*.5]);
      map.back.innerHTML=dots(real,'pos')+dots(noise.map(q=>generate(P,q)),'neg')}
    ring(map,X(f[0]),Y(f[1]));
    const box=(x,y,w,h,a,b,c='box')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" class="${c}"/>`+text(x+w/2,y+h/2-3,a,'m b '+(c==='full'?'inv':''))+text(x+w/2,y+h/2+14,b,'m '+(c==='full'?'inv':'s'));
    let s=`<g data-g="noise">${box(2,30,96,58,'Noise',f2(z[0])+', '+f2(z[1]))}${arrow('M98 59H137')}</g>`;
    s+=`<g data-g="generator">${box(140,30,118,58,'Generator','the forger','full')}${arrow('M258 59H297')}</g>`;
    s+=`<g><rect x="300" y="30" width="118" height="58" style="fill:var(--bg);stroke:var(--neg);stroke-width:4"/>${text(359,56,'Fake dot','m b')}${text(359,73,f2(f[0])+', '+f2(f[1]),'m s')}${arrow('M359 90V145')}</g>`;
    s+=`<g data-g="real"><rect x="2" y="148" width="118" height="58" style="fill:var(--bg);stroke:var(--pos);stroke-width:4"/>${text(61,174,'Real dots','m b')}${text(61,191,'from the ring','m s')}${arrow('M122 177H277')}</g>`;
    s+=`<g data-g="detective">${box(280,148,138,58,'Discriminator','the detective','full')}${arrow('M349 206V243')}</g>`;
    s+=`<rect x="280" y="246" width="138" height="40" class="box"/>${text(349,271,pct(p)+' real','m b')}`;
    s+=`<g data-g="feedback"><path class="wire" d="M280 266H199V91" marker-end="url(#ah)" style="stroke-dasharray:6 5;stroke:var(--sign);stroke-width:2.5"/>${text(190,240,'how to fool','e')}${text(190,256,'the detective','e')}</g>`;
    $('gan-net').innerHTML=svg(420,292,'Noise goes to the generator, fakes and real dots go to the discriminator',s);
    const far=Math.abs(Math.hypot(...f)-1);
    $('gan-say').textContent=`At step ${step}, the forger puts this fake ${far<.12?'on the ring':'off the ring'}. The detective finds it ${pct(p)} likely to be real.${k===n-1?' Near 50% means it can only guess.':''}`;
    mark(k);
  }
  for(const id of['gan-a','gan-b'])$(id).addEventListener('input',show);
  player('gan-play','gan-step',show);show();redraw.push(()=>show(true));
}

// ---- 6. Transformer
{
  const T=D.transformer;let swap=false,ask=8;
  curve('tf-curve',[['',T.losses,'pos']],i=>i+1,'steps');
  const fill=(id,list,v)=>{$(id).innerHTML=list.map(w=>`<option>${w}</option>`).join('');$(id).value=v;$(id).addEventListener('change',()=>{if(id==='tf-end')ask=8;show()})};
  fill('tf-animal',T.animals,'cat');fill('tf-verb',T.verbs,'dropped');fill('tf-object',T.objects,'ball');
  $('tf-end').innerHTML=[['Fits an animal',T.feelings],['Fits an object',T.features]].map(([l,w])=>`<optgroup label="${l}">${w.map(x=>`<option>${x}</option>`).join('')}</optgroup>`).join('');
  $('tf-end').value='hungry';$('tf-end').addEventListener('change',()=>{ask=8;show()});
  function show(refocus){
    const v=id=>$('tf-'+id).value,nouns=swap?[v('object'),v('animal')]:[v('animal'),v('object')],words=`the ${nouns[0]} ${v('verb')} the ${nouns[1]} because it was ${v('end')}`.split(' ');
    const R=transformer(T.weights,words.map(w=>T.vocab.indexOf(w))),W=R.weights[ask],y=i=>42+i*33,best=top(R.chances),em=Math.max(...R.embedded.flat().map(Math.abs));
    let l='',e='',a='',r='';
    words.forEach((w,i)=>{const me=i===ask;
      l+=`<g role="button" tabindex="0" data-w="${i}" aria-pressed="${me}" aria-label="Word ${i+1}, ${w}" style="cursor:pointer"><rect x="0" y="${y(i)-15}" width="76" height="29" class="${me?'full':''}" ${me?'':'fill="transparent"'}/>${text(7,y(i)+4.5,w,me?'b inv':'')}</g>`;
      e+=R.embedded[i].map((n,d)=>`<rect x="${84+d*4}" y="${y(i)-9}" width="4" height="18" style="fill:${heat(n,em*.7)}"/>`).join('');
      if(W[i]>.01)a+=`<path d="M152 ${y(ask)}C205 ${y(ask)} 215 ${y(i)} 268 ${y(i)}" style="fill:none;stroke:var(--pos);stroke-width:${(W[i]*16).toFixed(1)}"/>`;
      r+=text(276,y(i)+4.5,w,W[i]>.3?'b':'')+text(416,y(i)+4.5,pct(W[i]),'e '+(W[i]>.3?'b':'s'))});
    let s=text(7,16,'This word…','s')+text(276,16,'…looks at','s')+`${l}<g data-g="embed">${e}</g><g data-g="attend">${a}${r}</g>`;
    s+=`${arrow('M39 321V347')}<g data-g="attend"><rect x="2" y="350" width="112" height="40" class="box"/>${text(58,375,'Collect','m')}</g>${arrow('M114 370H147')}<g data-g="think"><rect x="150" y="350" width="112" height="40" class="box"/>${text(206,375,'Think','m')}</g>${arrow('M262 370H295')}<g data-g="answer"><rect x="298" y="350" width="120" height="40" class="full"/>${text(358,375,T.vocab[best],'m b inv')}</g>`;
    $('tf-net').innerHTML=svg(420,394,'Attention from one word to all nine words',s);
    if(refocus===true)$('tf-net').querySelector(`[data-w="${ask}"]`).focus({preventScroll:true});
    let m='';R.weights.forEach((row,i)=>{m+=text(74,92+i*28,words[i],'e '+(i===ask?'b':''))+`<g data-row="${i}" style="cursor:pointer">${row.map((w,j)=>`<rect x="${82+j*37}" y="${74+i*28}" width="36" height="27" style="fill:${heat(w)};stroke:var(--line);stroke-width:.7"><title>${esc(words[i])} looks at ${esc(words[j])}: ${pct(w)}</title></rect>`).join('')}</g>`});
    m+=words.map((w,j)=>`<text transform="translate(${104+j*37} 68) rotate(-55)">${esc(w)}</text>`).join('')+`<rect x="82" y="${74+ask*28}" width="332" height="27" style="fill:none;stroke:var(--sign);stroke-width:3.5;pointer-events:none"/>`;
    $('tf-map').innerHTML=svg(420,328,'Table of attention: rows look at columns',m);
    $('tf-bars').innerHTML=nouns.map(w=>[w,R.chances[T.vocab.indexOf(w)]]).map(x=>bars([x])).join('');
    $('tf-bars').querySelectorAll('.bar').forEach((b,i)=>b.classList.toggle('top',nouns[i]===T.vocab[best]));
    const at=top(W);
    $('tf-say').textContent=ask===8?`"${words.join(' ')}." Who or what was ${words[8]}? The network says the ${T.vocab[best]}. The word "${words[8]}" put ${pct(W[at])} of its attention on "${words[at]}".`:`"${words[ask]}" looks mostly at "${words[at]}" (${pct(W[at])}). Only the last word is used for the answer, so training never gave this word a job, and its pattern means little.`;
  }
  $('tf-swap').addEventListener('click',()=>{swap=!swap;ask=8;show()});
  $('tf-net').addEventListener('click',e=>{const g=e.target.closest('[data-w]');if(g){ask=+g.dataset.w;show(true)}});
  $('tf-map').addEventListener('click',e=>{const g=e.target.closest('[data-row]');if(g){ask=+g.dataset.row;show()}});
  show();
}

// ---- Buttons that light up a part in the diagram and in the code
const FIG={feedforward:'ff-net',convolutional:'cnn-net',recurrent:'rnn-net',autoencoder:'ae-net',gan:'gan-net',transformer:'tf-net'};
for(const box of document.querySelectorAll('.parts')){
  const net=box.dataset.net,fig=$(FIG[net]),code=$(net).querySelector('.code');let part='';
  const light=()=>{for(const g of fig.querySelectorAll('[data-g]'))g.classList.toggle('dim',!!part&&part!=='train'&&g.dataset.g!==part)};
  new MutationObserver(light).observe(fig,{childList:true});
  box.addEventListener('click',e=>{
    const b=e.target.closest('button');if(!b)return;
    part=part===b.dataset.part?'':b.dataset.part;
    for(const x of box.children)x.setAttribute('aria-pressed',x.dataset.part===part);
    let first=null;
    for(const row of code.children){const on=!!part&&(row.dataset.p||'').split(' ').includes(part);row.classList.toggle('on',on);if(on)first??=row}
    if(first)code.scrollTop=first.offsetTop-60;
    light();
  });
}
document.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&e.target.matches?.('g[role=button]')){e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}))}});
for(const b of document.querySelectorAll('.copy'))b.addEventListener('click',async()=>{
  const code=b.closest('.under').querySelector('.code');
  try{await navigator.clipboard.writeText(code.textContent);b.textContent='Copied'}
  catch{getSelection().selectAllChildren(code);b.textContent='Selected, now copy'}
  setTimeout(()=>b.textContent='Copy',2000)});
const recolor=()=>redraw.forEach(f=>f());
matchMedia('(prefers-color-scheme:dark)').addEventListener('change',recolor);
new MutationObserver(recolor).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
}
