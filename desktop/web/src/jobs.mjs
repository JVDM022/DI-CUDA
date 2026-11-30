const terminalStates=new Set(['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED']);
export function jobSummary(jobs,statuses={}) {
 const rows=Object.keys(jobs||{}).map(id=>statuses[id]||[]);
 const succeeded=rows.filter(([state,,code])=>state==='COMPLETED'&&code==='0:0').length;
 const terminal=rows.filter(([state])=>terminalStates.has((state||'').split(/[ +]/)[0])).length;
 return {total:rows.length,succeeded,terminal,active:rows.length>terminal,percent:rows.length?Math.round(succeeded/rows.length*100):0};
}
export function shouldRefresh({enabled,busy,total,active,lastAttempt,now}) {
 return enabled&&!busy&&total>0&&active&&now-lastAttempt>=2000;
}
