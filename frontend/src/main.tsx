import { lazy, StrictMode, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import '@fontsource-variable/inter'
import '@fontsource-variable/playfair-display'
import './styles/site.css'
import Site from './layouts/Site'
import { Loading } from './components/ui'
import Overview from './pages/Overview'
const Analyze = lazy(() => import('./pages/Analyze'))
const Compare = lazy(() => import('./pages/Compare'))
const Performance = lazy(() => import('./pages/Performance'))
const Dataset = lazy(() => import('./pages/Dataset'))
const Architecture = lazy(() => import('./pages/Architecture'))
const About = lazy(() => import('./pages/About'))

createRoot(document.getElementById('root')!).render(<StrictMode><BrowserRouter><Suspense fallback={<div className="wrap"><Loading/></div>}><Routes>
  <Route element={<Site/>}>
    <Route index element={<Overview/>}/>
    <Route path="analyze" element={<Analyze/>}/>
    <Route path="compare" element={<Compare/>}/>
    <Route path="performance" element={<Performance/>}/>
    <Route path="dataset" element={<Dataset/>}/>
    <Route path="architecture" element={<Architecture/>}/>
    <Route path="about" element={<About/>}/>
    <Route path="*" element={<div className="wrap inner"><h1>Page not found.</h1><Link className="text-link" to="/">Return to the overview</Link></div>}/>
  </Route>
</Routes></Suspense></BrowserRouter></StrictMode>)
