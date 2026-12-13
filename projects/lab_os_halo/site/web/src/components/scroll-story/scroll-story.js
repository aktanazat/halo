// All instruments, data and replays are simulated. No real hardware was used.
const story = document.getElementById('scroll-story');
if (story && 'IntersectionObserver' in window) mountStory(story);

function staggerHeadings(root) {
  const segment = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
  for (const heading of root.querySelectorAll('.ss-heading h2')) {
    const text = heading.textContent.trim();
    const visual = document.createElement('span');
    visual.setAttribute('aria-hidden', 'true');
    let index = 0;
    for (const chunk of text.split(/(\s+)/)) {
      if (!chunk.trim()) {
        visual.append(chunk);
        continue;
      }
      const word = document.createElement('span');
      word.className = 'ss-word';
      for (const { segment: letter } of segment.segment(chunk)) {
        const glyph = document.createElement('span');
        glyph.className = 'ss-glyph ss-motion';
        glyph.textContent = letter;
        glyph.style.setProperty('--ss-start', index++ * .011);
        word.append(glyph);
      }
      visual.append(word);
    }
    heading.setAttribute('aria-label', text);
    heading.replaceChildren(visual);
  }
}

function mountStory(root) {
  const media = matchMedia('(prefers-reduced-motion: no-preference) and (min-height: 621px)');
  const native = CSS.supports('animation-timeline: --ss-beat') &&
    CSS.supports('view-timeline: --ss-beat block') &&
    CSS.supports('view-timeline-inset: 0px 0px') &&
    CSS.supports('animation-range: contain 0% contain 100%');
  const score = root.querySelector('.ss-readback');
  const counter = score.querySelector('[data-ss-counter]').childNodes[0];
  const pin = score.querySelector('.ss-scene');
  const observed = native ? [score] : root.querySelectorAll('.ss-beat');
  const stock = 0.018;
  const tuned = 0.683;
  const active = new Map();
  const changed = [];
  let frame = null;
  let top = 0;
  let height = 0;
  let headingsReady = false;
  const observer = new IntersectionObserver(entries => {
    if (!media.matches) return;
    for (const entry of entries) {
      if (entry.isIntersecting) active.set(entry.target, -1);
      else active.delete(entry.target);
    }
    schedule();
  });

  function schedule() {
    if (active.size && frame === null) frame = requestAnimationFrame(render);
  }

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function render() {
    frame = null;
    for (const [beat, previous] of active) {
      const bounds = beat.getBoundingClientRect();
      const travel = Math.max(1, bounds.height - height + top);
      const progress = clamp((top - bounds.top) / travel);
      if (progress === previous) continue;
      active.set(beat, progress);
      changed.push(beat);
    }
    for (const beat of changed) {
      const progress = active.get(beat);
      if (!native) beat.style.setProperty('--ss-progress', progress);
      if (beat === score) {
        // Keep the numeric display aligned with the CSS bar's two keyframes.
        const elapsed = clamp((progress - 0.12) / (0.90 - 0.12));
        const value = (stock + (tuned - stock) * elapsed).toFixed(3);
        if (counter.data !== value) counter.data = value;
      }
    }
    changed.length = 0;
  }

  function measure() {
    top = parseFloat(getComputedStyle(pin).top) || 0;
    height = document.documentElement.clientHeight;
    schedule();
  }

  function configure() {
    if (media.matches) {
      if (!headingsReady && 'Segmenter' in Intl) {
        staggerHeadings(root);
        headingsReady = true;
      }
      root.dataset.ssMotion = native ? 'native' : 'fallback';
      measure();
      for (const beat of observed) observer.observe(beat);
      window.addEventListener('scroll', schedule, { passive: true });
      window.addEventListener('resize', measure);
    } else {
      delete root.dataset.ssMotion;
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      observer.disconnect();
      active.clear();
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', measure);
      counter.data = tuned.toFixed(3);
    }
  }

  media.addEventListener('change', configure);
  configure();
}
