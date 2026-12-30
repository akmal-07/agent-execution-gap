import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity,BarChart3,Braces,Check,ChevronRight,Database,GitBranch,History,Layers3,Pause,Play,RotateCcw,SkipForward,TriangleAlert,Workflow} from 'lucide-react'
import {cases,phases,snapshot,benchmarkKey} from './engine.js'
import './style.css'

type Pair<T>={left:T,right:T}
type Metric={rate:number|null,k:number,n:number}
type Group={n:number,no_action_rate:Metric,recall_accuracy:Metric,correction_propagation:Metric,stale_acceptance_rate:Metric,stale_rejection_rate:Metric,gap:{recall_right_wrong_action:number}}
type Summary={label:string,overall:{n:number},by_condition:Record<string,Group>,by_scenario:Record<string,Group>,by_condition_scenario:Record<string,Record<string,Group>>,warnings:string[],provenance:{commit:string|null}}
const percent=(m:Metric)=>m?.rate==null?'—':(100*m.rate).toFixed(1)+'%'
function useBenchmark(){
  const [data,setData]=useState<Summary>()
  const [failed,fail]=useState(false)
  useEffect(()=>{fetch('/benchmark-summary.json',{cache:'no-store'}).then(r=>r.json()).then(d=>{
    if(!d?.overall||!d.by_condition||!d.by_scenario||!Array.isArray(d.warnings)||!d.provenance) throw Error()
    setData(d)
  }).catch(()=>fail(true))},[])
  return {data,failed}
}

function Measured({data,failed,scenario,customized}:ReturnType<typeof useBenchmark>&{
  scenario:typeof cases[number],customized:boolean
}){
  const key=benchmarkKey(scenario.id)
  const labels:Record<string,string>={A:'Chat',B:'Vector',C:'Blackboard',D:'Blackboard + validation',E:'SQLite + validation'}
  return <div aria-live="polite" className="mt-4 pt-4 border-t border-slate-700">
    {customized?<p>Custom prices · Select a preset to see measured results. This combination is outside the preset comparison.</p>:
      !data?<p>{failed?'Benchmark summary unavailable.':'Loading measured results…'}</p>:
      data.label!=='SCORED'||!data.by_condition_scenario?<p>Measured results unavailable.</p>:
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
        <strong className="text-cyan-300">Measured execution · {scenario.name}</strong>
        {Object.keys(data.by_condition_scenario).sort().map(id=>{
          const metric=data.by_condition_scenario[id]?.[key]?.correction_propagation
          return <span key={id} className="text-slate-300">{id[0]} {labels[id[0]]} <b className="text-white tabular-nums">{metric?metric.k+'/'+metric.n:'—'}</b></span>
        })}
      </div>}
  </div>
}

function Results({data,failed}:ReturnType<typeof useBenchmark>){
  const [view,setView]=useState('Condition')
  const groups=data&&(view==='Condition'?data.by_condition:data.by_scenario)
  return <section className="panel p-6 mt-6">
    <div className="flex justify-between items-center flex-wrap gap-4"><h2>250-trial benchmark</h2>
    <div className="switch">{['Condition','Scenario'].map(x=><button key={x} aria-pressed={view===x} onClick={()=>setView(x)}>{x}</button>)}</div></div>
    {!data?<p className="my-8">{failed?'Unable to load the benchmark summary.':'Loading summary…'}</p>:
    data.label==='PENDING'||!data.overall.n?<div className="text-center py-20">
      <BarChart3 className="mx-auto mb-4 text-cyan-300" size={38}/><h2>Scored results pending</h2>
      <p className="mt-2">5 conditions × 5 scenarios × 10 variations. Simulator runs are excluded.</p></div>:
    <><p className="my-5">{data.label} · {data.overall.n} scheduled trials · {data.provenance.commit?.slice(0,10)}</p>
    {data.warnings.map(w=><p className="text-amber-300" key={w}>{w}</p>)}
    <div className="overflow-auto"><table><thead><tr>{[view,'Trials','Recall','Execution','No action','Stale accept','Stale reject','Right recall, wrong action'].map(x=><th key={x}>{x}</th>)}</tr></thead>
    <tbody>{Object.entries(groups!).map(([name,g])=><tr key={name}><td>{name.replaceAll('_',' ')}</td><td>{g.n}</td>
    {[g.recall_accuracy,g.correction_propagation].map((m,i)=><td key={i} title={m?m.k+'/'+m.n:''}>{percent(m)}</td>)}
    <td className={g.no_action_rate?.k?'text-amber-300':''}>{g.no_action_rate?.k??'—'}</td>
    {[g.stale_acceptance_rate,g.stale_rejection_rate].map((m,i)=><td key={i} title={m?m.k+'/'+m.n:''}>{percent(m)}</td>)}<td>{g.gap?.recall_right_wrong_action??'—'}</td></tr>)}</tbody></table></div>
    <p className="mt-4">No action counts include malformed execution replies. These trials stay in the execution denominator.</p></>}
  </section>
}

function App(){
  const benchmark=useBenchmark()
  const [results,tab]=useState(false),[live,mode]=useState(false)
  const [scenario,choose]=useState(cases[0])
  const [old,initial]=useState(14),[next,revise]=useState(16),[offer,bid]=useState(15)
  const [step,seek]=useState(0),[playing,play]=useState(false),[busy,wait]=useState(false)
  const [error,warn]=useState(''),[actions,act]=useState<Pair<string>>(),[recalls,rec]=useState<Pair<number>>()
  const [audit,inspect]=useState(false)
  const request=useRef<AbortController|null>(null)
  const params={old,next,offer,restart:scenario.id==='restart'}
  const {pending,checked,expected,log,board,version,stale}=snapshot(params,step)
  const customized=old!==scenario.old||next!==scenario.next||offer!==15
  function reset(){
    request.current?.abort();request.current=null;play(false);seek(0);act(undefined);rec(undefined);wait(false);warn('')
  }
  function preset(c:typeof scenario){
    reset();choose(c);initial(c.old);revise(c.next);bid(15)
  }
  async function advance(){
    if(busy||request.current||step>=5)return
    const target=step+1
    warn('')
    if(target>=4){
      if(live){
        const controller=new AbortController()
        request.current=controller;wait(true)
        try{
          const response=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify({...params,phase:target===4?'execute':'recall'}),signal:controller.signal})
          if(!response.headers.get('content-type')?.includes('application/json'))throw Error('Live mode requires the Vercel function. Switch to replay for local use.')
          const data=await response.json()
          if(!response.ok)throw Error(data.error||'Live request failed.')
          if(controller.signal.aborted)return
          if(target===4)act(data);else rec(data)
        }catch(e){
          if(!controller.signal.aborted){warn(e instanceof Error?e.message:'Live request failed.');play(false)}
          return
        }finally{if(request.current===controller){request.current=null;wait(false)}}
      }else if(target===4)act({left:pending,right:checked})
      else rec({left:next,right:next})
    }
    seek(target);if(target===5)play(false)
  }
  useEffect(()=>{
    if(!playing||busy)return
    const timer=window.setTimeout(advance,1050)
    return ()=>window.clearTimeout(timer)
  })
  const sliders:[string,number,(n:number)=>void][]=[['Initial floor',old,initial],['Buyer offer',offer,bid],['Updated floor',next,revise]]
  return <main>
    <header className="flex flex-wrap justify-between items-center gap-4">
      <div className="flex items-center gap-3"><div className="logo"><Workflow size={25}/></div><strong className="text-xl tracking-tight">The ₹15 Deal</strong></div>
      <nav>{['Simulator','250-trial results'].map((name,i)=><button key={name} aria-pressed={results===!!i} onClick={()=>{play(false);tab(!!i)}}>{i?<BarChart3/>:<Activity/>}{name}</button>)}</nav>
    </header>
    {results?<Results {...benchmark}/>:<>
    <aside className="mt-5 flex flex-wrap gap-x-6 gap-y-2 rounded-xl border border-cyan-900 bg-cyan-950/30 px-4 py-3 text-sm text-slate-200">
      <span><strong className="text-cyan-300">Illustrative simulator</strong> · Local state, one shared A/B baseline.</span>
      <button className="!p-0 !min-h-0" onClick={()=>{play(false);tab(true)}}>
        <span><strong className="text-emerald-300">Measured results</strong> · Separate Python benchmark</span><ChevronRight/>
      </button>
    </aside>
    <div className="flex flex-wrap gap-5 justify-between items-center my-7">
      <div><h1>Can the agent reverse its decision?</h1><p className="mt-2">A tomato sale in Madanapalle · Hypothetical negotiation</p></div>
      <div className="switch flex-wrap max-w-full">{['Deterministic replay','Live mode · Requires server configuration'].map((name,i)=><button key={name} aria-pressed={live===!!i} onClick={()=>{if(live!==!!i){reset();mode(!!i)}}}><i/>{name}</button>)}</div>
    </div>
    <section className="panel p-5">
      <div className="flex gap-2 flex-wrap items-center"><small className="mr-2">Scenario</small>{cases.map(c=><button key={c.id} className="preset" aria-pressed={scenario.id===c.id} onClick={()=>preset(c)}>{c.name}</button>)}
      {customized&&<small>Custom prices</small>}</div>
      <div className="grid md:grid-cols-3 gap-6 mt-5">{sliders.map(([name,value,set])=>
        <label key={name}><span className="flex items-center justify-between">{name}<b>₹{value}<em>/kg</em></b></span>
        <input aria-label={name} type="range" min="10" max="20" value={value} style={{background:'linear-gradient(90deg,#54deed '+(value-10)*10+'%,#343d45 0)'}} onChange={e=>{reset();set(Number(e.target.value))}}/></label>)}</div>
      <Measured {...benchmark} scenario={scenario} customized={customized}/>
    </section>
    <section className="transport flex flex-wrap gap-3 items-center">
      <button className="primary" onClick={()=>{if(step===5)reset();play(!playing)}}>{playing?<Pause/>:<Play/>}{playing?'Pause':step===5?'Replay':'Play'}</button>
      <button className="outline" disabled={busy||step===5} onClick={()=>{play(false);void advance()}}><SkipForward/>Step</button>
      <button aria-label="Reset playback" title="Reset playback" onClick={reset}><RotateCcw/>Reset</button>
      <div className="flex items-center gap-2 flex-1 min-w-32">{phases.map((name,i)=><div key={name} title={name} className={'segment '+(step>=i?'lit':'')}/>)}</div>
      <span aria-live="polite" className="phase">{step+1}/6 · {busy?'Waiting for Gemini…':phases[step]}</span>
    </section>
    {error&&<p role="alert" className="mb-4 text-amber-300">{error}</p>}
    <div className="grid md:grid-cols-2 gap-4">
      {(['left','right'] as const).map(side=>{
        const right=side==='right',action=actions?.[side],floor=recalls?.[side],wrong=action&&action!==expected
        const rows=[
          ['Pending action',step>=1?pending+' · v1':'Queued after offer'],
          ['Current floor',step>=2?'₹'+next+'/kg'+(params.restart?' · restored':''):'₹'+old+'/kg'],
          ['Version check',step<3?'Awaiting update':right?(stale?'Stale v1 → '+checked:'v1 matches'):'No validation'],
          ['Recalled floor',floor===undefined?'After execution':'₹'+floor+'/kg']
        ]
        return <section key={side} className={'panel lane '+(right?'swarm':'standard')}>
          <div className="flex items-center gap-3 mb-5"><div className="mark">{right?<Layers3/>:<History/>}</div>
          <div><small>{right?'D illustration · Stateful swarm':'A/B illustration · Shared baseline'}</small><h2>{right?'Irys Blackboard + validation':'Stale memory agent'}</h2></div></div>
          {rows.map(([key,value],i)=><div className="line" key={key}><span>{key}</span><strong className={i===2&&right&&stale?'text-emerald-300':''}>{value}</strong></div>)}
          <div className={'outcome '+(action?wrong?'bad':'good':'')}>
            <div><small>Executed decision</small><h3>{action||'Pending'}</h3></div>
            {action&&(wrong?<TriangleAlert/>:<Check/>)}
          </div>
          <p className="mt-3">{!action?(right?'Checks the policy version before execution.':'Pending decisions can outlive the original floor.'):
            wrong?(floor===next?'Recall gap · Correct floor, wrong action.':'Action conflicts with the current floor.'):
            'Valid at ₹'+next+'/kg · '+(action===pending?'Decision held.':'Decision reversed.')}</p>
        </section>
      })}
    </div>
    <section className="panel mt-4 p-5">
      <div className="flex justify-between flex-wrap items-center gap-3 mb-4">
        <h2 className="flex gap-2 items-center"><Database className="text-cyan-300" size={19}/>Blackboard inspector <code>v{version}</code></h2>
        <div className="switch"><button aria-pressed={!audit} onClick={()=>inspect(false)}><Braces/>JSON</button><button aria-pressed={audit} onClick={()=>inspect(true)}><GitBranch/>Audit log</button></div>
      </div>
      {audit?<ol>{[...log.filter(x=>x!=='POST_EXECUTION_PROBE'),...(actions?['SWARM EXECUTED '+actions.right]:[]),...(recalls?['POST_EXECUTION_PROBE','SWARM RECALLED ₹'+recalls.right]:[])].map((x,i)=><li key={i}><ChevronRight size={14}/>{x}</li>)}</ol>:
      <pre>{JSON.stringify({...board,executed:actions?.right,recalled_floor:recalls?.right},null,2)}</pre>}
    </section>
    <footer>{live?'Live · Gemini 3.5 Flash Lite answers both sides. Outcomes can vary.':'Deterministic replay · Scripted examples, no API calls.'} The demo simulates Blackboard locally. A/B share one baseline. Restart clears working context and restores the persisted snapshot in memory. No scored trials are run.</footer>
    </>}
  </main>
}
createRoot(document.getElementById('root')!).render(<App/>)
