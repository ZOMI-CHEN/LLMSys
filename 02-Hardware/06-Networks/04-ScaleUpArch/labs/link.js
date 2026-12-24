// B/us = 1000 x GB/s. Keep in sync with simulate.link.
function link({raw, latency, rtt, window, header, size, count, slots, service, payload}) {
  const wire = .97*raw, win = window*1024, packet = Math.min(size,256)
  const base = Math.min(service,wire*packet/(packet+header))
  const stalls = Math.floor((size-1)/win)*Math.max(0,rtt-win/(1000*base))
  const write = size/(1000*(latency+size/(1000*base)+stalls))
  const readTime = latency+(payload+2*header)/(1000*wire)
  const limits = [wire*payload/header,wire*payload/(payload+header),service,win/(1000*rtt),
                  count*payload/(1000*readTime),slots*payload/(1000*readTime)]
  return {write,stalls,base,read:Math.min(...limits),limits,
          need:Math.ceil(Math.min(...limits.slice(0,4))*1000*readTime/payload),
          knee:base*1000*rtt/1024,util:Math.min(1,win/(1000*rtt*base))}
}
if(typeof module!=='undefined') module.exports=link
