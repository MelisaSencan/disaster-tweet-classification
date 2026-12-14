import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { labelName } from '../services/content'
import type { Model, Prediction } from '../types'

type Result = { model: Model; prediction: Prediction }
import { chartGrid, chartInk, chartTooltip, modelStyle } from './chartStyle'
const milliseconds = (value: number) => `${Number(value.toPrecision(3))} ms`

function wrapped(text: unknown, limit: number) {
  const lines: string[] = []
  for (const word of String(text ?? '').split(' ')) {
    if (lines.length && lines[lines.length - 1].length + word.length + 1 <= limit) lines[lines.length - 1] += ` ${word}`
    else lines.push(word)
  }
  return lines
}

export function InferenceChart({ results }: { results: Result[] }) {
  const [scale, setScale] = useState('linear')
  const data = results.map(({model, prediction}) => ({ id: model.id, model: model.name, time: prediction.inference_ms }))
  const positive = data.every(row => row.time > 0)
  const logarithmic = positive && scale === 'log'
  const maximum = logarithmic ? 10 ** Math.ceil(Math.log10(Math.max(...data.map(row => row.time)))) : 'auto'
  const minimum = logarithmic ? 10 ** (Math.floor(Math.log10(Math.min(...data.map(row => row.time)))) - 1) : 0
  return <div className="chart" data-testid="inference-chart">
    <label htmlFor="latency-scale">Latency scale</label>
    <select id="latency-scale" value={scale} onChange={event => setScale(event.target.value)}>
      <option value="linear">Linear (ms)</option><option value="log" disabled={!positive}>Logarithmic (ms)</option>
    </select>
    <ResponsiveContainer width="100%" height={254}><BarChart data={data} margin={{top: 20, right: 5, left: 1, bottom: 0}}>
      <CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/>
      <XAxis type="category" dataKey="model" interval={0} height={44} tick={({x, y, payload}) =>
        <text x={x} y={y + 8} textAnchor="middle" fontSize={10} fill="#252824">
          {wrapped(payload.value, 12).map((line, i) => <tspan key={i} x={x} dy={i ? 12 : 0}>{line}</tspan>)}
        </text>}/>
      <YAxis scale={logarithmic ? 'log' : 'linear'} domain={[minimum, maximum]} width={55} fontSize={10}
        label={{ value: 'Milliseconds (ms)', angle: -90, position: 'insideLeft', style: { textAnchor: 'middle', fontSize: 10 } }}/>
      <Tooltip contentStyle={chartTooltip} formatter={value => [milliseconds(Number(value)), 'Inference']}/>
      <Bar dataKey="time" maxBarSize={56} radius={[3, 3, 0, 0]} isAnimationActive={false}>
        {data.map(row => <Cell key={row.id} fill={modelStyle[row.id].color}/>)}
        <LabelList dataKey="time" position="top" fill={chartInk} fontSize={10} formatter={value => milliseconds(Number(value))}/>
      </Bar>
    </BarChart></ResponsiveContainer>
  </div>
}

export function CategoryChart({ results }: { results: Result[] }) {
  const [width, setWidth] = useState(340)
  const cats = [...new Set(results.flatMap(item => Object.keys(item.prediction.probabilities)))]
  const rows = cats.map(category => ({
    category: labelName(category), ...Object.fromEntries(results.map(item => [item.model.name, item.prediction.probabilities[category]])),
  }))
  const peak = Math.max(...results.flatMap(item => Object.values(item.prediction.probabilities)))
  // Round upward with headroom while keeping the actual probability values unmodified.
  const step = 10 ** Math.floor(Math.log10(peak || 1)) / 2
  const max = Math.min(1, Math.max(step, Math.ceil(peak / step) * step))
  const labelWidth = Math.min(180, Math.max(110, Math.floor(width * .4)))
  const height = cats.length * 49 + 85
  return <div className="chart" data-testid="category-chart">
    <ResponsiveContainer width="100%" height={height} onResize={setWidth}>
      <BarChart data={rows} layout="vertical" margin={{top: 5, right: 12, left: 0, bottom: 4}} barGap={1}>
        <CartesianGrid horizontal={false} stroke={chartGrid} strokeDasharray="2 4"/>
        <XAxis type="number" domain={[0, max]} allowDataOverflow tickCount={4} fontSize={10}
          tickFormatter={value => `${Number((value * 100).toPrecision(3))}%`}/>
        <YAxis type="category" dataKey="category" interval={0} width={labelWidth} tick={({x, y, payload}) => {
          const lines = wrapped(payload.value, Math.floor(labelWidth / 6))
          return <text x={x - 5} y={y - (lines.length - 1) * 5.5 + 3} textAnchor="end" fontSize={10} fill="#252824">
            {lines.map((line, i) => <tspan key={i} x={x - 5} dy={i ? 11 : 0}>{line}</tspan>)}
          </text>
        }}/>
        <Tooltip formatter={(value, name) => [`${Number((Number(value) * 100).toPrecision(7))}%`, name]}
          wrapperStyle={{maxWidth: '100%'}} contentStyle={{...chartTooltip, whiteSpace: 'normal'}}/>
        <Legend wrapperStyle={{fontSize: 11}}/>
        {results.map(({model}) => <Bar key={model.id} dataKey={model.name} fill={modelStyle[model.id].color} barSize={7} isAnimationActive={false}/>)}
      </BarChart>
    </ResponsiveContainer>
  </div>
}
