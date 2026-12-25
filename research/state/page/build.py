import json
def sv(m, f, fmt, tag="span", cls=""):
    c = f' class="{cls} dash-skeleton"' if cls else ' class="dash-skeleton"'
    return f'<{tag}{c} data-draw="sv" data-m="{m}" data-f="{f}" data-fmt="{fmt}" data-source="summary" data-field="{f}" data-where="market={m}">—</{tag}>'
def card(m, nm, ix):
    l = m.lower()
    return f'''<article class="ms-card" id="card-{l}" data-embeddable>
  <h2 class="ms-h2">{nm} <span class="ms-sub">{ix} {sv(m,"level","lvl")} (전일 대비 {sv(m,"chg1d","sp")})</span></h2>
  <div class="ms-big">{sv(m,"comp_pct","n0","span","ms-num")}<span class="ms-zone">{sv(m,"zone","zn")}</span></div>
  <p class="ms-cap">종합 점수(0~100) · 2006년 이후 분포에서의 백분위로, 0에 가까울수록 공포, 100에 가까울수록 과열</p>
  <div class="ms-gauge dash-skeleton" data-draw="gauge" data-m="{m}" data-source="summary"></div>
  <p class="ms-p">52주(최근 1년) 최고치는 {sv(m,"high_date","text")}의 {sv(m,"high252","lvl")}이고, 현재는 그보다 {sv(m,"dd252","sp","b")} 수준입니다.</p>
  <p class="ms-p">개별 지표 {sv(m,"n_ind","n0")}개를 구간별로 나누면 공포 {sv(m,"n_fear","n0","b")}개 · 약세 {sv(m,"n_weak","n0","b")}개 · 중립 {sv(m,"n_mid","n0","b")}개 · 강세 {sv(m,"n_strong","n0","b")}개 · 과열 {sv(m,"n_hot","n0","b")}개입니다.</p>
  <p class="ms-p">과거에 종합 점수가 지금과 같은 구간이었던 날은 {sv(m,"z_days","int")}거래일입니다. 그날로부터 60거래일(약 3개월) 뒤 지수 수익률은 평균 {sv(m,"z_f60","sp","b")}였고, 오른 경우는 {sv(m,"z_w60","p1","b")}였습니다. 전체 기간 평균은 {sv(m,"base60","sp")}, 오른 경우는 {sv(m,"bw60","p1")}입니다.</p>
</article>'''
def market(m, nm, ix, since_b):
    l = m.lower()
    return f'''<section class="ms-sec" id="{l}">
  <h2 class="ms-h2" id="{l}-h">{nm} · 지표별 현재 위치</h2>
  <p class="ms-p ms-wide">점 하나가 지표 하나입니다. 각 지표의 현재 값이 2006년 이후(시장 폭 지표는 {since_b}년 이후) 분포에서 어느 위치(백분위)에 있는지를 나타내며, 왼쪽일수록 공포, 오른쪽일수록 과열입니다. 변동성·VIX·환율 변화처럼 값이 클수록 불안한 지표는 방향을 뒤집어 맞췄습니다. 속이 빈 점은 방향을 정하지 않은 참고 지표입니다. 점에 마우스를 올리면 설명과 과거 결과가 나옵니다.</p>
  <div class="ms-card" id="{l}-strip" data-embeddable><h3 class="ms-h3">{nm} · 지표별 위치(백분위)</h3><div class="ms-chart ms-strip dash-skeleton" data-draw="strip" data-m="{m}" data-source="indicators"></div></div>
  <div class="ms-card" id="{l}-table"><h3 class="ms-h3">지표별 설명과, 과거에 지금과 같은 위치였던 날 이후의 {ix} 수익률</h3>
    <div class="ms-scroll"><table class="ms-table" data-source="indicators" data-row-key="id"><thead><tr><th class="ms-l" data-field="easy">지표</th><th class="ms-l" data-field="what">설명</th><th data-field="value">현재 값</th><th data-field="pct">백분위</th><th class="ms-l" data-field="zone">구간</th><th data-field="days">같은 위치였던 거래일</th><th data-field="f20">20일 뒤 평균</th><th data-field="w20">20일 뒤 상승 비율</th><th data-field="f60">60일 뒤 평균</th><th data-field="w60">60일 뒤 상승 비율</th><th data-field="p10_60">하위 10%</th><th data-field="p90_60">상위 10%</th></tr></thead><tbody data-draw="indTable" data-m="{m}"></tbody></table></div>
    <p class="ms-cap">백분위는 그 지표의 과거 값 중 현재 값 이하였던 날의 비율입니다. 변동성·VIX·환율 변화는 값이 클수록 불안한 지표라서 백분위가 높을수록 공포 쪽입니다. 같은 위치였던 거래일은 백분위가 지금과 5 이내로 가까웠던 과거 거래일입니다. 20거래일은 약 1개월, 60거래일은 약 3개월입니다. 전체 기간 평균은 20일 뒤 {sv(m,"base20","sp")}(상승 비율 {sv(m,"bw20","p1")}), 60일 뒤 {sv(m,"base60","sp")}({sv(m,"bw60","p1")})입니다. 하위 10%와 상위 10%는 60일 뒤 수익률을 낮은 순으로 줄 세웠을 때 아래에서 10%, 90% 지점의 값으로, 평균만으로는 보이지 않는 결과의 편차를 보여 줍니다.</p></div>
  <div class="ms-card" id="{l}-hist" data-embeddable><h3 class="ms-h3">{nm} · 최근 3년의 {ix}와 종합 점수</h3><div class="ms-chart ms-hist dash-skeleton" data-draw="hist" data-m="{m}" data-source="history"></div>
    <p class="ms-cap">아래 그림의 두 선은 모두 0~100 범위입니다. 종합 점수가 10 미만이면 공포 구간, 90 이상이면 과열 구간입니다(점선).</p></div>
  <div class="ms-two">
    <div class="ms-card" id="{l}-zones"><h3 class="ms-h3">종합 점수 구간별, 이후 {ix} 수익률</h3>
      <div class="ms-scroll"><table class="ms-table" data-source="zones" data-row-key="id"><thead><tr><th class="ms-l" data-field="zone">구간</th><th>점수 범위</th><th data-field="days">거래일</th><th data-field="episodes">시기 수</th><th data-field="f20">20일 뒤 평균</th><th data-field="w20">상승 비율</th><th data-field="f60">60일 뒤 평균</th><th data-field="w60">상승 비율</th><th data-field="p10_60">하위 10%</th><th data-field="p90_60">상위 10%</th></tr></thead><tbody data-draw="zoneTable" data-m="{m}"></tbody></table></div>
      <p class="ms-cap">굵은 줄이 현재 구간입니다. 시기 수는 20거래일 넘게 떨어진 묶음을 서로 다른 시기로 센 것입니다. 같은 상태가 며칠씩 이어지면 표본이 겹치므로, 거래일 수가 많아도 독립적인 사례는 시기 수만큼입니다.</p></div>
    <div class="ms-card" id="{l}-analogs"><h3 class="ms-h3">지금과 가장 비슷했던 과거 시점 6개</h3>
      <div class="ms-scroll"><table class="ms-table" data-source="analogs" data-row-key="id"><thead><tr><th class="ms-l" data-field="date">날짜</th><th data-field="level">{ix}</th><th data-field="dd252">52주 고점 대비</th><th data-field="comp_pct">종합 점수</th><th data-field="f20">20일 뒤</th><th data-field="f60">60일 뒤</th><th data-field="f120">120일 뒤</th></tr></thead><tbody data-draw="anaTable" data-m="{m}"></tbody></table></div>
      <p class="ms-cap">종합 점수를 이루는 여섯 지표의 위치가 지금과 가장 가까웠던 날입니다(서로 60거래일 이상 떨어진 날만 골랐습니다). 이후 결과가 시점마다 크게 달랐으므로, 비슷한 상태라고 해서 같은 결과가 나온다고 볼 수는 없습니다.</p></div>
  </div>
</section>'''
def study(m, nm):
    return f'''<p class="ms-p ms-wide"><b>{nm}.</b> 앞선 탐색에서 무작위로 사서 20거래일 보유했을 때 수익이 가장 컸던 상태는, 50일선 위 종목 비율이 {sv(m,"best_thr","p1")} 이하로 떨어져 대부분의 종목이 하락 추세였던 때입니다. 그때는 거래당 평균 {sv(m,"best_f20","sp")}, 승률 {sv(m,"best_w20","p1")}였습니다. 마지막으로 그 상태였던 날은 {sv(m,"last_low_date","text")}이고, 현재는 {sv(m,"b50","p1","b")}로 그 상태가 아닙니다. 현재와 같은 구간({sv(m,"study_lo","p1")} ~ {sv(m,"study_hi","p1")})에서는 거래당 평균 {sv(m,"study_f20","sp","b")}, 승률 {sv(m,"study_w20","p1")}였고, 전체 평균은 {sv(m,"study_base20","sp")}, 승률 {sv(m,"study_bw20","p1")}입니다.</p>'''
css = '''
.ms{word-break:keep-all;overflow-wrap:anywhere;display:flex;flex-direction:column;gap:var(--cds-gap-xl);color:var(--color-fg);font-family:var(--font-anthropic-sans);font-size:var(--cds-font-size-body);line-height:1.6}
.ms-title{font-family:var(--font-anthropic-serif);font-weight:400;font-size:var(--cds-font-size-title);margin:0 0 var(--cds-gap-sm);line-height:1.25}
.ms-lede{margin:0 0 var(--cds-gap-sm);max-width:70ch;font-size:var(--cds-font-size-heading);line-height:1.5}
.ms-p{margin:0;max-width:70ch}
.ms-wide{max-width:78ch}
.ms-cap{margin:0;color:var(--color-fg-muted);font-size:var(--cds-font-size-caption);line-height:1.5;max-width:90ch}
.ms-h2{font-size:var(--cds-font-size-heading);font-weight:var(--cds-font-weight-medium);margin:0;line-height:1.35}
.ms-h3{font-size:var(--cds-font-size-body);font-weight:var(--cds-font-weight-medium);margin:0}
.ms-sub{color:var(--color-fg-muted);font-weight:400;font-size:var(--cds-font-size-body);font-variant-numeric:tabular-nums;white-space:nowrap}
.ms-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:var(--cds-gap-lg)}
.ms-two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:var(--cds-gap-lg)}
.ms-sec{display:flex;flex-direction:column;gap:var(--cds-gap-lg)}
.ms-card{background:var(--color-panel);border:1px solid var(--color-border-line);border-radius:var(--cds-radius);padding:var(--cds-pad-lg);display:flex;flex-direction:column;gap:var(--cds-gap-md);min-width:0}
.ms-big{display:flex;align-items:baseline;gap:var(--cds-gap-md);flex-wrap:wrap}
.ms-num{font-family:var(--font-anthropic-serif);font-weight:400;font-size:calc(var(--cds-font-size-title) * 1.6);line-height:1;font-variant-numeric:tabular-nums;min-width:1.2em;display:inline-block}
.ms-zone{font-size:var(--cds-font-size-heading);font-weight:var(--cds-font-weight-medium)}
.ms-gauge{min-height:58px;position:relative}
.ms-chart{position:relative;min-width:0}
.ms-strip{min-height:560px}
.ms-hist{min-height:380px}
.ms-chart svg,.ms-gauge svg{display:block;width:100%;height:auto;overflow:visible}
.ms-chart text,.ms-gauge text{font-family:var(--font-anthropic-sans);font-size:var(--cds-font-size-caption);fill:var(--cds-text-secondary);font-variant-numeric:tabular-nums}
.ms-chart text.ms-k,.ms-gauge text.ms-k{fill:var(--color-fg)}
.ms-chart text.ms-v{fill:var(--color-fg);font-weight:var(--cds-font-weight-medium)}
.ms-tip{position:absolute;pointer-events:none;background:var(--cds-surface-popover);border:1px solid var(--cds-border);box-shadow:var(--cds-shadow-popover);border-radius:var(--cds-radius);padding:var(--cds-pad-sm) var(--cds-pad-md);font-size:var(--cds-font-size-caption);line-height:1.5;color:var(--color-fg);max-width:260px;z-index:2;font-variant-numeric:tabular-nums}
.ms-tip b{font-weight:var(--cds-font-weight-medium)}
.ms-tip span{color:var(--cds-text-secondary)}
.ms-scroll{overflow-x:auto;min-width:0}
.ms-table{border-collapse:collapse;width:100%;font-size:var(--cds-font-size-caption);line-height:1.45}
.ms-table th,.ms-table td{padding:var(--cds-pad-sm);border-bottom:1px solid var(--color-border-line);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;vertical-align:middle}
.ms-table th{vertical-align:bottom}
.ms-table th{color:var(--color-fg-muted);font-weight:var(--cds-font-weight-medium)}
.ms-table .ms-l{text-align:left}
.ms-table td.ms-l{white-space:normal;min-width:11em}
.ms-table tbody tr:last-child td{border-bottom:0}
.ms-table tr.ms-now td{font-weight:var(--cds-font-weight-medium);background:color-mix(in srgb,var(--color-fg) 6%,transparent)}
.ms-details{color:var(--color-fg-muted);font-size:var(--cds-font-size-caption);max-width:90ch}
.ms-details summary{cursor:pointer;color:var(--color-fg)}
.ms-details ul{margin:var(--cds-gap-sm) 0 0;padding-left:1.3em;display:flex;flex-direction:column;gap:var(--cds-gap-xs)}
.ms-list{margin:0;padding-left:1.3em;display:flex;flex-direction:column;gap:var(--cds-gap-xs);max-width:78ch}
.ms-table td.ms-what{white-space:normal;min-width:22em;text-align:left;color:var(--color-fg-muted)}
.ms-err{color:var(--color-fg-muted);font-size:var(--cds-font-size-caption)}
'''
js = r'''
const ZB=[['공포',0,10],['약세',10,30],['중립',30,70],['강세',70,90],['과열',90,100]];
const ZN={'방향 없음':'참고 지표'};
const F={zn:v=>ZN[v]||String(v),of100:v=>'100번 중 '+d3.format('.0f')(v)+'번',p0:v=>d3.format('.0f')(v)+'%',text:v=>String(v),n0:d3.format('.0f'),int:d3.format(',d'),lvl:d3.format(',.2f'),sp:v=>d3.format('+.2f')(v)+'%',p1:v=>d3.format('.1f')(v)+'%',n1:d3.format('.1f')};
const ok=v=>v!==null&&v!==undefined&&v!=='';
const rowsOf=(id,m)=>{const g=dash.data(id);return {g,rows:g.status==='ok'?g.data.filter(r=>r.market===m):[]};};
function ready(el,g){if(g.status==='loading')return false;el.classList.remove('dash-skeleton');if(g.status!=='ok'){el.replaceChildren();const p=document.createElement('p');p.className='ms-err';p.textContent=g.status==='error'?'자료를 불러오지 못했습니다.':'—';el.append(p);return false;}return true;}
dash.draw('sv',el=>{const g=dash.data('summary');if(g.status==='loading')return;el.classList.remove('dash-skeleton');const r=g.status==='ok'&&g.data.find(r=>r.market===el.dataset.m),v=r?r[el.dataset.f]:null;el.textContent=ok(v)?F[el.dataset.fmt](v):'—';});
function bands(svg,x,y0,y1,labelY){
  svg.append('g').selectAll('line').data([0,10,30,70,90,100]).join('line').attr('x1',d=>x(d)).attr('x2',d=>x(d)).attr('y1',y0).attr('y2',y1).style('stroke','var(--cds-chart-grid)');
  if(labelY!=null)svg.append('g').selectAll('text').data(ZB).join('text').attr('x',d=>x((d[1]+d[2])/2)).attr('y',labelY).attr('text-anchor','middle').text(d=>d[0]);
}
dash.draw('gauge',el=>{const {g,rows}=rowsOf('summary',el.dataset.m);if(!ready(el,g))return;const r=rows[0];if(!r){el.textContent='—';return;}
  const W=Math.max(220,el.clientWidth),H=58,x=d3.scaleLinear([0,100],[8,W-8]);
  const svg=d3.create('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label',`종합 점수 ${F.n0(r.comp_pct)}, ${r.zone} 구간`);
  bands(svg,x,18,34,50);svg.append('line').attr('x1',x(0)).attr('x2',x(100)).attr('y1',26).attr('y2',26).style('stroke','var(--cds-chart-axis)');
  svg.append('circle').attr('cx',x(r.comp_pct)).attr('cy',26).attr('r',7).style('fill',dash.colors[0]).style('stroke','var(--color-panel)').style('stroke-width',2);
  svg.append('text').attr('class','ms-k').attr('x',Math.min(W-14,Math.max(14,x(r.comp_pct)))).attr('y',11).attr('text-anchor','middle').text(F.n0(r.comp_pct));
  el.replaceChildren(svg.node());});
const valText=r=>!ok(r.value)?'—':(r.signed==='Y'?d3.format('+,.2f'):d3.format(',.2f'))(r.value)+r.unit;
function tipBox(el){const t=document.createElement('div');t.className='ms-tip';t.hidden=true;el.append(t);
  return {show(lines,px,py){t.replaceChildren();lines.forEach(([a,b],i)=>{const d=document.createElement('div');if(i===0){const s=document.createElement('b');s.textContent=a;d.append(s);}else{const s=document.createElement('span');s.textContent=a+' ';d.append(s,document.createTextNode(b));}t.append(d);});t.hidden=false;const w=t.offsetWidth,h=t.offsetHeight,W=el.clientWidth;t.style.left=Math.max(0,Math.min(W-w,px+12))+'px';t.style.top=Math.max(0,py-h-10)+'px';},hide(){t.hidden=true;}};}
dash.draw('strip',el=>{const {g,rows}=rowsOf('indicators',el.dataset.m);if(!ready(el,g))return;
  const R=rows.slice().sort((a,b)=>a.ord-b.ord),W=Math.max(260,el.clientWidth),x=d3.scaleLinear([0,100],[8,W-8]),RH=44,GH=30,TOP=22;let y=TOP;const pos=[];let grp=null;
  for(const r of R){if(r.grp!==grp){grp=r.grp;pos.push({h:r.grp_easy||r.grp,y});y+=GH;}pos.push({r,y});y+=RH;}
  const H=y+6,svg=d3.create('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','지표별 백분위 위치. 왼쪽이 공포, 오른쪽이 과열');
  bands(svg,x,TOP-4,H-4,12);
  for(const p of pos){if(p.h){svg.append('text').attr('x',x(0)).attr('y',p.y+20).style('font-weight','var(--cds-font-weight-medium)').text(p.h);continue;}
    const r=p.r,s=ok(r.score)?r.score:r.pct,gg=svg.append('g');
    gg.append('text').attr('class','ms-k').attr('x',x(0)).attr('y',p.y+14).text(r.easy||r.name);
    gg.append('text').attr('class','ms-v').attr('x',x(100)).attr('y',p.y+14).attr('text-anchor','end').text(valText(r));
    gg.append('line').attr('x1',x(0)).attr('x2',x(100)).attr('y1',p.y+29).attr('y2',p.y+29).style('stroke','var(--cds-chart-axis)');
    gg.append('circle').attr('cx',x(s)).attr('cy',p.y+29).attr('r',6).style('fill',ok(r.score)?dash.colors[0]:'var(--color-panel)').style('stroke',ok(r.score)?'var(--color-panel)':'var(--cds-chart-muted)').style('stroke-width',2);
    gg.append('rect').attr('x',0).attr('y',p.y).attr('width',W).attr('height',RH).style('fill','transparent').datum(r);}
  const wrap=document.createElement('div');wrap.style.position='relative';wrap.append(svg.node());el.replaceChildren(wrap);const tip=tipBox(wrap);
  svg.selectAll('rect').on('pointermove',(ev,r)=>{const b=wrap.getBoundingClientRect();tip.show([[(r.easy||r.name)+' '+valText(r)],['설명',r.what||''],['백분위',F.n1(r.pct)+' · '+F.zn(r.zone)],['같은 위치',F.int(r.days)+'거래일 · 서로 다른 시기 '+r.episodes+'번'],['20일 뒤',F.sp(r.f20)+' · 상승 비율 '+F.p1(r.w20)],['60일 뒤',F.sp(r.f60)+' · 상승 비율 '+F.p1(r.w60)]],ev.clientX-b.left,ev.clientY-b.top);}).on('pointerleave',()=>tip.hide());});
function fillTable(tb,rows,cols,cls){tb.replaceChildren(...rows.map(r=>{const tr=document.createElement('tr');tr.dataset.key=r.id;if(cls&&cls(r))tr.className=cls(r);for(const [f,fmt,l] of cols){const td=document.createElement('td');if(l)td.className=l===2?'ms-what':'ms-l';td.textContent=typeof fmt==='function'?fmt(r):(ok(r[f])?F[fmt](r[f]):'—');tr.append(td);}return tr;}));}
dash.draw('indTable',el=>{const {g,rows}=rowsOf('indicators',el.dataset.m);if(g.status==='loading')return;
  fillTable(el,rows.slice().sort((a,b)=>a.ord-b.ord),[['easy','text',1],['what','text',2],['value',valText],['pct','n1'],['zone','zn',1],['days','int'],['f20','sp'],['w20','p1'],['f60','sp'],['w60','p1'],['p10_60','sp'],['p90_60','sp']]);});
dash.draw('zoneTable',el=>{const {g,rows}=rowsOf('zones',el.dataset.m);if(g.status==='loading')return;
  fillTable(el,rows,[['zone','zn',1],['lo',r=>r.lo+' ~ '+r.hi],['days','int'],['episodes','n0'],['f20','sp'],['w20','p1'],['f60','sp'],['w60','p1'],['p10_60','sp'],['p90_60','sp']],r=>r.current?'ms-now':'');});
dash.draw('anaTable',el=>{const {g,rows}=rowsOf('analogs',el.dataset.m);if(g.status==='loading')return;
  fillTable(el,rows.slice().sort((a,b)=>a.rank-b.rank),[['date','text',1],['level','lvl'],['dd252','sp'],['comp_pct','n1'],['f20','sp'],['f60','sp'],['f120','sp']]);});
dash.draw('hist',el=>{const {g,rows}=rowsOf('history',el.dataset.m);if(!ready(el,g))return;if(!rows.length){el.textContent='—';return;}
  const D=rows.map(r=>({...r,d:new Date(r.date+'T00:00:00Z')})).sort((a,b)=>a.d-b.d),W=Math.max(260,el.clientWidth),L=4,Rm=8,T1=40,H1=190,T2=T1+H1+62,H2=120,H=T2+H2+26;
  const x=d3.scaleUtc(d3.extent(D,d=>d.d),[L,W-Rm]),vals=D.flatMap(d=>[d.close,d.ma200]).filter(ok),y1=d3.scaleLinear(d3.extent(vals),[T1+H1,T1]).nice(4),y2=d3.scaleLinear([0,100],[T2+H2,T2]);
  const svg=d3.create('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','최근 3년의 지수와 200일 이동평균, 종합 점수와 50일선 위 종목 비율');
  const labs=[],grid=(yy,ticks,fmt)=>{const gq=svg.append('g');gq.selectAll('line').data(ticks).join('line').attr('x1',L).attr('x2',W-Rm).attr('y1',d=>yy(d)).attr('y2',d=>yy(d)).style('stroke','var(--cds-chart-grid)');labs.push([yy,ticks,fmt]);};
  grid(y1,y1.ticks(4),d3.format(','));grid(y2,[0,50,100],d=>d);
  svg.append('g').selectAll('line').data([10,90]).join('line').attr('x1',L).attr('x2',W-Rm).attr('y1',d=>y2(d)).attr('y2',d=>y2(d)).style('stroke','var(--cds-chart-reference)').style('stroke-dasharray','4 4');
  const tk=x.ticks(W<520?4:7),tf=d3.utcFormat('%Y.%m');svg.append('g').selectAll('text').data(tk).join('text').attr('x',d=>x(d)).attr('y',H-6).attr('text-anchor','middle').text(tf);
  const line=(f,yy)=>d3.line().defined(d=>ok(d[f])).x(d=>x(d.d)).y(d=>yy(d[f]));
  const path=(f,yy,col,w,dash_)=>svg.append('path').attr('d',line(f,yy)(D)).style('fill','none').style('stroke',col).style('stroke-width',w).style('stroke-linejoin','round').style('stroke-dasharray',dash_||null);
  path('ma200',y1,'var(--cds-chart-muted)',1.5);path('close',y1,dash.colors[0],2);path('b50',y2,dash.colors[1],1.5);path('comp_pct',y2,dash.colors[0],2);
  for(const [yy,ticks,fmt] of labs)svg.append('g').selectAll('text').data(ticks).join('text').attr('x',L).attr('y',d=>yy(d)-4).style('paint-order','stroke').style('stroke','var(--color-panel)').style('stroke-width','3px').text(fmt);
  const leg=(yy,items)=>{let lx=L;for(const [t,col] of items){svg.append('line').attr('x1',lx).attr('x2',lx+16).attr('y1',yy-4).attr('y2',yy-4).style('stroke',col).style('stroke-width',2);const tx=svg.append('text').attr('class','ms-k').attr('x',lx+20).attr('y',yy).text(t);lx+=20+t.length*12+14;}};
  leg(T1-26,[['지수 종가',dash.colors[0]],['200일 이동평균','var(--cds-chart-muted)']]);leg(T2-26,[['종합 점수',dash.colors[0]],['50일선 위 종목 비율(%)',dash.colors[1]]]);
  const cur=svg.append('line').attr('y1',T1).attr('y2',T2+H2).style('stroke','var(--cds-chart-axis)').style('display','none');
  const wrap=document.createElement('div');wrap.style.position='relative';wrap.append(svg.node());el.replaceChildren(wrap);const tip=tipBox(wrap),bis=d3.bisector(d=>d.d).center;
  svg.append('rect').attr('x',L).attr('y',T1).attr('width',W-L-Rm).attr('height',T2+H2-T1).style('fill','transparent').on('pointermove',ev=>{const b=wrap.getBoundingClientRect(),sx=(ev.clientX-b.left)*W/b.width,d=D[bis(D,x.invert(sx))];if(!d)return;cur.attr('x1',x(d.d)).attr('x2',x(d.d)).style('display',null);
    tip.show([[d.date],['지수',F.lvl(d.close)],['200일 이동평균',ok(d.ma200)?F.lvl(d.ma200):'—'],['종합 점수',ok(d.comp_pct)?F.n1(d.comp_pct):'—'],['50일선 위 종목',ok(d.b50)?F.p1(d.b50):'—']],x(d.d)*b.width/W,ev.clientY-b.top);}).on('pointerleave',()=>{tip.hide();cur.style('display','none');});});
'''
html = f'''<meta name="dash-one-writer">
<meta name="dash-form" content="dashboard">
<style>{css}</style>
<div class="ms">
<header>
  <h1 class="ms-title" id="title">현재 시장 상태 평가</h1>
  <p class="ms-lede" id="takeaway">{sv("US","asof","text")} 종가 기준으로 미국 시장은 {sv("US","zone","zn","b")}(종합 점수 {sv("US","comp_pct","n0","b")}), 한국 시장은 {sv("KR","zone","zn","b")}(종합 점수 {sv("KR","comp_pct","n0","b")}) 구간입니다.</p>
  <p class="ms-cap">종합 점수는 지수의 낙폭, 추세, 최근 수익률, 변동성을 보는 여섯 지표가 2006년 이후 분포에서 어느 위치인지를 0~100으로 나타낸 값입니다. 매주 일요일에 갱신합니다.</p>
</header>
<section class="ms-card" id="howto">
  <h2 class="ms-h2">읽는 법</h2>
  <ul class="ms-list">
    <li><b>백분위</b>는 과거 모든 거래일의 값을 작은 순서로 줄 세웠을 때 현재 값이 아래에서 몇 %에 해당하는지입니다. 백분위 15라면 과거 거래일의 85%는 지금보다 값이 높았다는 뜻입니다.</li>
    <li>점수가 <b>낮을수록 공포</b> 쪽입니다. 지수가 고점에서 많이 내려와 있고 변동성이 큰 상태입니다. 점수가 <b>높을수록 과열</b> 쪽입니다. 지수가 많이 올라 있고 변동성이 작은 상태입니다.</li>
    <li>구간은 점수 10 미만 <b>공포</b>, 30 미만 <b>약세</b>, 70 미만 <b>중립</b>, 90 미만 <b>강세</b>, 90 이상 <b>과열</b>로 나눴습니다.</li>
    <li>"이후 수익률"은 과거에 같은 위치였던 날들의 결과를 집계한 통계입니다. 평균이 좋아도 개별 결과의 편차가 컸으므로, 앞으로의 수익률을 예측하는 값은 아닙니다.</li>
  </ul>
</section>
<section class="ms-grid" id="cards">
{card("US","미국","S&P 500")}
{card("KR","한국","코스피")}
</section>
{market("US","미국","S&P 500",2006)}
{market("KR","한국","코스피",2015)}
<section class="ms-sec" id="study">
  <h2 class="ms-h2" id="study-h">앞선 탐색에서 수익이 가장 컸던 상태와 현재의 비교</h2>
  {study("US","미국")}
  {study("KR","한국")}
  <p class="ms-cap">이 문단의 수치는 개별 종목을 다음 날 시가에 사서 20거래일 뒤 종가에 판 결과이며, 왕복 거래 비용(미국 0.1%, 한국 0.3%)을 뺀 값입니다. 위쪽 표들은 지수 수익률이라 기준이 다릅니다.</p>
</section>
<details class="ms-details" id="notes">
  <summary>용어 설명과 한계</summary>
  <ul>
    <li><b>백분위</b>는 2006년 이후(시장 폭 지표는 미국 2006년, 한국 2015년 이후) 모든 거래일 가운데 현재 값 이하였던 날의 비율입니다.</li>
    <li><b>점수의 방향.</b> 변동성, VIX, 환율 변화처럼 값이 클수록 불안한 지표는 백분위를 뒤집어(100 − 백분위), 어느 지표든 낮은 점수가 공포, 높은 점수가 과열이 되게 맞췄습니다.</li>
    <li><b>구간 경계</b>(10·30·70·90)는 제가 정한 기준이며, 표준으로 정해진 값이 아닙니다.</li>
    <li><b>종합 점수</b>는 52주 고점 대비 하락률, 200일 이동평균 대비, 20일·60일 수익률, RSI, 20일 변동성 여섯 지표 점수의 평균을 구한 뒤 그 평균의 백분위를 다시 구한 값입니다. VIX, 시장 폭, 신용·금리·환율 지표는 종합 점수에 넣지 않고 따로 보여 줍니다.</li>
    <li><b>이동평균</b>은 최근 N거래일 종가의 평균으로, 매일 가장 오래된 날을 빼고 새 날을 넣어 다시 계산합니다. 주가가 이동평균 위에 있으면 그 기간의 평균 매수 가격보다 높다는 뜻이어서 추세 판단에 씁니다.</li>
    <li><b>변동성</b>은 일간 등락률의 표준편차입니다. 연율은 이를 1년(252거래일) 기준으로 환산한 값입니다.</li>
    <li><b>시장 폭</b> 지표는 현재 상장되어 있는 대형 종목(미국 {sv("US","n_stocks","int")}개, 한국 {sv("KR","n_stocks","int")}개)으로 계산했습니다. 중간에 상장폐지된 종목이 빠져 있어(생존 편향) 과거 수치가 실제보다 다소 좋게 나옵니다.</li>
    <li><b>이후 수익률</b>은 해당 날짜 종가에서 20·60·120거래일 뒤 종가까지의 지수 수익률입니다. 미국은 배당을 포함한 SPY, 한국은 코스피 지수 기준이며 거래 비용과 세금은 반영하지 않았습니다.</li>
    <li><b>표본의 겹침.</b> 같은 상태가 며칠씩 이어지면 하루하루가 따로 집계됩니다. 그래서 거래일 수가 수백 일이어도 서로 독립적인 사례(시기 수)는 수십 번 수준이고, 평균의 신뢰도도 그만큼 낮습니다.</li>
    <li>한국 변동성 지수(VKOSPI)는 구하지 못해 미국 VIX를 대신 넣었습니다.</li>
    <li>수치는 매주 일요일에 직전 금요일 종가까지의 시세로 다시 계산해 갱신합니다. 주중에는 바뀌지 않습니다. 과거 통계를 정리한 자료이며 매수·매도 권유가 아닙니다.</li>
  </ul>
</details>
</div>
<script>{js}</script>
'''
open("index.html", "w").write(html)
json.dump({"text": html}, open("doc_index.json", "w"), ensure_ascii=False)
print(len(html.encode()), "bytes")
