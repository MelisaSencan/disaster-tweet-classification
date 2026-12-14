import { useEffect, useState } from 'react'
import { Activity, ArrowUpRight, AudioLines, BookOpen, ChartNoAxesColumn, Database, GitCompareArrows, House, Menu, PanelLeftClose, PanelLeftOpen, X } from 'lucide-react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { motion, useReducedMotion } from 'framer-motion'
import { useApi } from '../services/api'
import { source, projectName } from '../services/content'
import terrain from '../assets/sidebar-relief.svg'
import type { Health } from '../types'

const routes = [
  ['/', 'Overview', House], ['/analyze', 'Tweet Analysis', AudioLines], ['/compare', 'Model Comparison', GitCompareArrows],
  ['/performance', 'Performance', ChartNoAxesColumn], ['/dataset', 'Dataset Analytics', Database],
  ['/architecture', 'Model Architecture', Activity], ['/about', 'About the Project', BookOpen],
] as const

function Brand() {
  return <Link className="brand" to="/" aria-label={projectName}><span className="brand-mark"><Activity size={17}/></span><span>{projectName}</span></Link>
}

export default function Site() {
  const [menu, setMenu] = useState(false)
  const [compact, setCompact] = useState(false)
  const loc = useLocation()
  const reduceMotion = useReducedMotion()
  const { data } = useApi<Health>('health')
  useEffect(() => {
    document.title = `${routes.find(([path]) => path === loc.pathname)?.[1] || 'Research'} — ${projectName}`
    if (loc.hash) document.getElementById(loc.hash.slice(1))?.scrollIntoView()
    else window.scrollTo(0, 0)
  }, [loc.pathname, loc.hash])
  useEffect(() => {
    if (!menu) return
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') setMenu(false) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [menu])
  return <div className={`site-shell ${compact ? 'compact' : ''}`}>
    <a className="skip" href="#content">Skip to content</a>
    <header className="mobile-header"><Brand/><button className="menu-toggle" onClick={() => setMenu(!menu)} aria-expanded={menu} aria-controls="primary-nav" aria-label={menu ? 'Close navigation' : 'Open navigation'}>{menu ? <X/> : <Menu/>}</button></header>
    {menu && <button className="drawer-scrim" type="button" onClick={() => setMenu(false)} aria-label="Dismiss navigation"/>}
    <aside className={`side-rail ${menu ? 'open' : ''}`}>
      <div className="side-brand"><Brand/><button className="drawer-close" type="button" onClick={() => setMenu(false)} aria-label="Close sidebar"><X size={17}/></button></div>
      <nav id="primary-nav" className="side-nav" aria-label="Primary navigation">
        {routes.map(([path, label, Icon]) => <NavLink key={path} to={path} end={path === '/'} aria-label={label} title={label} onClick={() => setMenu(false)}><Icon size={17} strokeWidth={1.7}/><span>{label}</span></NavLink>)}
      </nav>
      <div className="side-bottom"><img src={terrain} alt="" aria-hidden/><button className="rail-toggle" type="button" onClick={() => setCompact(!compact)} aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'}>{compact ? <PanelLeftOpen size={17}/> : <><PanelLeftClose size={17}/> Collapse sidebar</>}</button></div>
    </aside>
    <div className="site-content">
      {data?.notice && <div className="dev-notice" role="status">{data.notice}</div>}
      <main id="content"><motion.div key={loc.pathname} initial={reduceMotion ? false : { opacity: .7, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: reduceMotion ? 0 : .2 }}><Outlet/></motion.div></main>
      <footer className="site-footer"><div className="wrap footer-grid">
        <div><Brand/><p>Academic research prototype</p></div>
        <div><h2>Explore</h2><Link to="/dataset">Dataset analytics</Link><Link to="/performance">Evaluation</Link><Link to="/architecture">Architectures</Link></div>
        <div><h2>Research</h2><a href={source}>QCRI / HumAID-all <ArrowUpRight size={13}/></a><Link to="/about#references">References</Link><Link to="/about#limitations">Project limitations</Link></div>
      </div><div className="wrap footer-note">Use qualified human judgment for emergency response decisions.</div></footer>
    </div>
  </div>
}
