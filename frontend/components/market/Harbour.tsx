'use client'

import { useEffect, useRef, useState } from 'react'

export default function Harbour({ page }: { page: string }) {
  return <Scene key={page} scene={page} />
}

function Scene({ scene }: { scene: string }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [visible, setVisible] = useState(false)
  const [reducedMotion, setReducedMotion] = useState(false)

  useEffect(() => {
    const media = matchMedia('(prefers-reduced-motion: reduce)')
    const sync = () => setReducedMotion(media.matches)
    sync()
    media.addEventListener('change', sync)
    const el = ref.current!
    const observer = new IntersectionObserver(([entry]) =>
      setVisible(entry.isIntersecting),
    )
    observer.observe(el)
    return () => {
      observer.disconnect()
      media.removeEventListener('change', sync)
    }
  }, [scene])

  useEffect(() => {
    const el = ref.current!
    const update = () => {
      if (reducedMotion || !visible || document.hidden) el.pause()
      else el.play().catch(() => {})
    }
    update()
    document.addEventListener('visibilitychange', update)
    return () => {
      document.removeEventListener('visibilitychange', update)
    }
  }, [reducedMotion, visible, scene])

  return (
    <div className="harbour" data-scene={scene}>
      <video
        key={scene}
        ref={ref}
        src={'/cinema/' + scene + '.mp4'}
        poster={'/cinema/' + scene + '.jpg'}
        loop
        muted
        playsInline
        preload="none"
        aria-hidden="true"
      />
    </div>
  )
}
