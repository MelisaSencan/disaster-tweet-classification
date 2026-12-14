import { useState, type CSSProperties } from "react"
import type { DatasetInfo } from '../types'
import { labelName, number } from '../services/content'

export function Distribution({ info, dark = false }: { info: DatasetInfo; dark?: boolean }) {
  const rows = Object.entries(info.distribution).map(([id, item]) => ({ id, ...item })).sort((a, b) => b.count - a.count)
  return <div className={dark ? 'distribution dark' : 'distribution'} aria-label="Category distribution, original dataset">
    {rows.map(row => <div className="dist-row" key={row.id}>
      <span>{labelName(row.id)}</span>
      <div className="dist-track"><button type="button" style={{ width: `${row.count / rows[0].count * 100}%` }} aria-label={`${labelName(row.id)}, ${number(row.count)} tweets`}><span role="tooltip">{number(row.count)} tweets · {row.percent_of_labeled_rows.toFixed(2)}%</span></button></div>
      <span className="tabular">{number(row.count)}</span>
    </div>)}
  </div>
}


const tones = ['#a63d2f','#344f42','#bb9564','#727b62','#c2745b','#9a8b6c','#5c6c5b','#d1ad81','#79453a','#4e5547']

export function Donut({ info }: { info: DatasetInfo }) {
  const [selected, choose] = useState<string | null>(null)
  const rows = Object.entries(info.distribution).sort((a,b) => b[1].count - a[1].count)
  const total = info.original_total
  const sum = rows.reduce((value, [, entry]) => value + entry.count, 0)
  let offset = 0
  const active = selected ? info.distribution[selected] : undefined
  if (!rows.length || !sum) return <p className="muted">Category distribution unavailable.</p>
  return <div className="donut-layout">
    <div className="donut-visual">
      <svg viewBox="0 0 200 200" role="img" aria-label="Original HumAID category distribution">
        {rows.map(([id, item], index) => {
          const share = item.count / sum * 100
          const start = offset
          offset += share
          return <circle key={id} cx="100" cy="100" r="76" pathLength="100" transform="rotate(-90 100 100)" fill="none"
            stroke={tones[index % tones.length]} strokeWidth={selected === id ? 27 : 23}
            strokeDasharray={`${share} ${100-share}`} strokeDashoffset={-start}
            opacity={selected && selected !== id ? .42 : 1} onMouseEnter={() => choose(id)} onMouseLeave={() => choose(null)}/>
        })}
      </svg>
      <div className="donut-center"><strong>{number(total)}</strong><span>Original tweets</span></div>
      {selected && active && <div className="donut-tooltip" role="tooltip">{labelName(selected)} · {number(active.count)} · {active.percent_of_labeled_rows.toFixed(2)}%</div>}
    </div>
    <ul className="donut-legend">
      {rows.map(([id, entry], index) => <li key={id}><button onMouseEnter={() => choose(id)} onMouseLeave={() => choose(null)}
        onFocus={() => choose(id)} onBlur={() => choose(null)} onClick={() => choose(selected === id ? null : id)}
        style={{ '--slice': tones[index % tones.length] } as CSSProperties}
        aria-label={`${labelName(id)}, ${number(entry.count)} tweets, ${entry.percent_of_labeled_rows.toFixed(2)} percent`}>
        <i/><span>{labelName(id)}</span><b>{entry.percent_of_labeled_rows.toFixed(1)}%</b>
      </button></li>)}
    </ul>
  </div>
}
