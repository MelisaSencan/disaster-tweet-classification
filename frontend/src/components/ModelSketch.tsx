import type { ModelId } from '../types'

export default function ModelSketch({ id }: { id: ModelId }) {
  const xs = [22,48,74,100,126,152]
  return <svg className={`model-sketch ${id}`} viewBox="0 0 180 100" aria-hidden="true">
    <path d="M0 25H180M0 50H180M0 75H180M30 0V100M60 0V100M90 0V100M120 0V100M150 0V100" stroke="currentColor" opacity=".10"/>
    {id === 'textcnn' && <g stroke="currentColor" fill="none">
      {xs.map(x => <rect key={x} x={x-7} y="29" width="15" height="15"/>)}
      <rect x="14" y="24" width="70" height="25" strokeWidth="2"/><rect x="39" y="55" width="97" height="18" strokeWidth="2" opacity=".75"/>
      <path d="M46 49v15H24m63 9v13H153" strokeDasharray="3 3"/>
    </g>}
    {id === 'bilstm' && <g stroke="currentColor" fill="none">
      <path d="M19 28H161l-9-7m9 7-9 7M162 69H18l9-7m-9 7 9 7" strokeWidth="2"/>
      {xs.slice(1,5).map(x => <g key={x}><path d={`M${x} 28v41`} strokeDasharray="3 3"/><circle cx={x} cy="28" r="5" fill="currentColor"/><circle cx={x} cy="69" r="5" fill="currentColor"/></g>)}
    </g>}
    {id === 'bert_full' && <g stroke="currentColor">
      {xs.slice(0,5).flatMap((x,i) => xs.slice(1,6).map((y,j) => <path key={`${i}-${j}`} d={`M${x} 24 Q${(x+y)/2} 44 ${y} 75`} fill="none" opacity={i===j ? .8 : .25}/>))}
      {xs.slice(0,5).map(x => <circle key={x} cx={x} cy="24" r="4" fill="currentColor"/>)}
      {xs.slice(1,6).map(x => <circle key={x} cx={x} cy="75" r="4" fill="currentColor"/>)}
    </g>}
    {id === 'bert_lora' && <g stroke="currentColor" fill="none">
      <path d="M23 19h52v62H23zM23 40h52M23 60h52M40 19v62M58 19v62" opacity=".65"/>
      <path d="M85 50h14m-7-7v14M109 36h23v32h-23zm36-17h13v62h-13zM109 46h23m-23 11h23m13-18h13m-13 22h13" strokeWidth="1.5"/>
    </g>}
  </svg>
}
