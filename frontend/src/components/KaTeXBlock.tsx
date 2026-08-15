import { useEffect, useRef } from 'react';
import katex from 'katex';

interface KaTeXBlockProps {
  math: string;
  inline?: boolean;
}

export default function KaTeXBlock({ math, inline = false }: KaTeXBlockProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (containerRef.current) {
      try {
        katex.render(math, containerRef.current, {
          displayMode: !inline,
          throwOnError: false,
        });
      } catch (err) {
        console.error('KaTeX render error:', err);
        containerRef.current.textContent = math;
      }
    }
  }, [math, inline]);

  return <span ref={containerRef} />;
}
