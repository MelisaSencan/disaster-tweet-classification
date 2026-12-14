import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { DatasetInfo } from "../types"
import { number } from "../services/content"

export function Histogram({ rows }: { rows: NonNullable<DatasetInfo['histogram']> }) {
  return <div className="chart" aria-label="Histogram of tweet length in whitespace-separated words">
    <ResponsiveContainer width="100%" height={240}><BarChart data={rows}>
      <XAxis dataKey="range" fontSize={10} minTickGap={14}/><YAxis width={54} fontSize={10}/>
      <Tooltip formatter={(value: number) => [number(value), 'Tweets']}/>
      <Bar dataKey="count" fill="#a63d2f" isAnimationActive={false}/>
    </BarChart></ResponsiveContainer>
  </div>
}
