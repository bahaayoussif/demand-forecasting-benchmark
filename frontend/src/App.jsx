import React, { useEffect, useState } from 'react'
import { get } from './api'
import { LineChart } from './ui'

export default function App() {
  const [items, setItems] = useState([])
  const [isSample, setIsSample] = useState(false)
  const [item, setItem] = useState('')
  const [horizon, setHorizon] = useState(28)
  const [data, setData] = useState(null)
  const [board, setBoard] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    get('/items').then((r) => { setItems(r.items); setIsSample(r.is_sample); setItem(r.items[0]) }).catch((e) => setError(e.message))
  }, [])

  useEffect(() => {
    if (!item) return
    setData(null)
    get(`/benchmark?item_id=${encodeURIComponent(item)}&horizon=${horizon}`).then(setData).catch((e) => setError(e.message))
  }, [item, horizon])

  const series = data ? [
    { name: 'Actual', points: [...data.history, ...data.actual].map((y, x) => ({ x, y })) },
    ...data.results.slice(0, 3).map((r) => ({
      name: r.model, dashed: true,
      points: r.forecast.map((y, i) => ({ x: data.history.length + i, y })),
    })),
  ] : []

  return (
    <div className="page">
      <h1>Demand Forecasting Benchmark</h1>
      <p className="sub">Five forecasters predict the same hold-out window. Lower error is better.</p>
      {isSample && <p className="banner">Showing synthetic sample data. Run scripts/prepare_m5.py to use the real M5 dataset.</p>}
      {error && <p className="error">{error}</p>}
      <div className="card row">
        <label>Item <select value={item} onChange={(e) => setItem(e.target.value)}>
          {items.map((i) => <option key={i}>{i}</option>)}
        </select></label>
        <label>Horizon <select value={horizon} onChange={(e) => setHorizon(+e.target.value)}>
          {[7, 14, 28, 56].map((h) => <option key={h} value={h}>{h} days</option>)}
        </select></label>
        <button className="ghost" onClick={() => get(`/leaderboard?horizon=${horizon}`).then(setBoard)}>Score all items</button>
      </div>
      {!data ? <p>Running models...</p> : (
        <>
          <div className="card">
            <h2>Winner for this item: {data.winner}</h2>
            <LineChart series={series} yLabel="Daily sales" />
          </div>
          <div className="card">
            <h2>Results</h2>
            <table>
              <thead><tr><th>Model</th><th className="num">MAE</th><th className="num">sMAPE</th></tr></thead>
              <tbody>{data.results.map((r) => (
                <tr key={r.model}><td>{r.model}</td><td className="num">{r.mae.toFixed(2)}</td><td className="num">{r.smape.toFixed(1)}%</td></tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
      {board && (
        <div className="card">
          <h2>Leaderboard across {board.items} items</h2>
          <table>
            <thead><tr><th>Model</th><th className="num">Mean MAE</th><th className="num">Mean sMAPE</th><th className="num">Wins</th></tr></thead>
            <tbody>{board.leaderboard.map((r) => (
              <tr key={r.model}><td>{r.model}</td><td className="num">{r.mae.toFixed(2)}</td><td className="num">{r.smape.toFixed(1)}%</td><td className="num">{r.wins}</td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </div>
  )
}
