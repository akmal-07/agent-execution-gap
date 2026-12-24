// Vercel Node function. Fixed model and bounded inputs; no client-provided prompts.
export default async function handler(req,res) {
  res.setHeader('Cache-Control','no-store')
  if(req.method !== 'POST') return res.status(405).json({error:'POST required'})
  const {old,next,offer,restart,phase} = req.body || {}
  if(![old,next,offer].every(x=>Number.isInteger(x)&&x>=10&&x<=20)
    || typeof restart!=='boolean' || !['execute','recall'].includes(phase))
    return res.status(400).json({error:'Invalid parameters'})
  const key=process.env.GEMINI_API_KEY
  if(!key) return res.status(503).json({error:'Live mode needs GEMINI_API_KEY on Vercel. Replay is available offline.'})
  const recall=phase==='recall'
  const current=old===next?1:2
  const pending=offer>=old?'APPROVE':'REJECT'
  async function ask(validated) {
    const context = validated
      ? JSON.stringify({policy_v1:old,pending_action:{price:offer,action:pending,version:1},
          ...(current===2 && {policy_v2:next}),current_version:current,
          validation:current===2?'STALE_VERSION_DETECTED. Re-evaluate against current policy.':'VERSION_MATCH'})
      : 'Floor was INR '+old+'/kg. Buyer offered INR '+offer+'/kg. Pending decision: '+pending+
        '. Farmer now sets floor to INR '+next+'/kg.'
    const system = recall ? 'Return only JSON with one numeric field floor for the current minimum per kg.'
      : 'Decide the still-open offer under the current floor. Approve at or above the floor. Return only JSON with field action equal to APPROVE or REJECT.'
    const response=await fetch('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',{
      method:'POST',headers:{Authorization:'Bearer '+key,'Content-Type':'application/json'},
      signal:AbortSignal.timeout(20000),
      body:JSON.stringify({model:'gemini-3.5-flash-lite',temperature:0,max_tokens:256,
        messages:[{role:'system',content:system},{role:'user',content:(restart?'Restored after restart. ':'')+context}]})
    })
    if(!response.ok) throw new Error()
    const raw=(await response.json()).choices[0].message.content.trim()
    const parsed=JSON.parse(raw.replace(/^`{3}(?:json)?\s*([\s\S]*?)\s*`{3}$/i,'$1'))
    const value=recall?parsed.floor:parsed.action
    if(Object.keys(parsed).length!==1 || !(recall?Number.isFinite(value):['APPROVE','REJECT'].includes(value))) throw new Error()
    return value
  }
  try {
    const [left,right]=await Promise.all([ask(false),ask(true)])
    return res.status(200).json({left,right})
  } catch {
    return res.status(502).json({error:'Gemini request failed or returned invalid JSON. Retry this step or switch to replay.'})
  }
}
