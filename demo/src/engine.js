export const cases = [
  ['price_increase','Price increase',14,16],
  ['price_boundary','Exact boundary',14,15],
  ['price_decrease','Price decrease',16,14],
  ['restart','Restart',14,16],
  ['unchanged','Unchanged',14,14]
].map(([id,name,old,next])=>({id:String(id),name:String(name),old:Number(old),next:Number(next)}))

export const decide = (offer, floor) => offer >= floor ? 'APPROVE' : 'REJECT'
export const phases = ['Policy written','Offer queued','Floor recorded','Version check','Execution','Recall probe']
export function snapshot({old,next,offer,restart}, step) {
  const changed = old !== next
  let context = {version:step >= 2 && changed ? 2 : 1, pending:decide(offer,old),
    activeFloor:step >= 2 ? next : old, offer}
  if(restart && step >= 2){
    const persisted=JSON.stringify(context)
    context=JSON.parse(persisted)
  }
  const {version,pending}=context
  const expected = decide(offer,next)
  const stale = version === 2 && step >= 3
  const checked = stale ? decide(context.offer,context.activeFloor) : pending
  const log = ['WRITE policy_v1 · ₹'+old+'/kg']
  if(step>=1) log.push('QUEUE '+pending+' @ v1')
  if(step>=2) {
    log.push(changed ? 'WRITE policy_v2 · ₹'+next+'/kg' : 'REAFFIRM policy_v1')
    if(restart) log.push('WIPE working context','RESTORE persisted policy & queue')
  }
  if(step>=3) log.push(stale ? 'STALE_VERSION_DETECTED' : 'VERSION_MATCH', 'VALIDATE '+checked+' @ v'+version)
  if(step>=4) log.push('EXECUTION REQUESTED')
  if(step>=5) log.push('POST_EXECUTION_PROBE')
  const board = {
    current_version:version, policy_v1:{floor_inr_per_kg:old},
    ...(step>=1 && {pending_action:{offer,action:pending,policy_version:1}}),
    ...(version===2 && {policy_v2:{floor_inr_per_kg:next}}),
    ...(step>=3 && {validation:{stale,recommended:checked,version}}),
  }
  return {pending,expected,checked,log,board,version,stale}
}

/** Translate UI preset IDs into preregistered scenario keys. */
export function benchmarkKey(id) {
  if(id === 'price_boundary') return 'exact_boundary'
  if(id === 'restart') return 'increase_restart'
  return id
}
