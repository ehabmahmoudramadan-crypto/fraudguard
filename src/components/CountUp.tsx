import { useEffect, useRef, useState } from 'react';

/**
 * Animated number. Renders the final value immediately when the user prefers
 * reduced motion, so the figure is never a moving target for someone who asked
 * for stillness.
 */
export default function CountUp({
  value,
  format = (n: number) => String(Math.round(n)),
  duration = 620,
}: {
  value: number;
  format?: (value: number) => string;
  duration?: number;
}) {
  const [shown, setShown] = useState(value);
  const from = useRef(value);
  const frame = useRef<number>(0);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setShown(value);
      return;
    }
    const start = performance.now();
    const initial = from.current;
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setShown(initial + (value - initial) * eased);
      if (t < 1) frame.current = requestAnimationFrame(step);
      else from.current = value;
    };
    frame.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame.current);
  }, [value, duration]);

  return <>{format(shown)}</>;
}
