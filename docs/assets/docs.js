/* Reading enhancements only. All content and figures are present without JavaScript. */
document.querySelectorAll('[data-print]').forEach(button => {
  button.hidden = false;
  button.addEventListener('click', () => window.print());
});

const contents = document.querySelector('.toc');
if (contents && 'IntersectionObserver' in window) {
  const links = [...contents.querySelectorAll('a[href^="#"]')];
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if (!visible.length) return;
    links.forEach(link => {
      if (link.hash === `#${visible[0].target.id}`) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }, { rootMargin: '-15% 0px -65% 0px', threshold: 0 });
  links.forEach(link => { const section = document.getElementById(link.hash.slice(1)); if (section) observer.observe(section); });
}

document.querySelectorAll('[data-cache-demo]').forEach(demo => {
  const slider = demo.querySelector('input');
  demo.querySelector('.sim-controls').hidden = false;
  const update = () => {
    const steps = Number(slider.value), sink = 64, windowSize = 256;
    const recent = Math.min(steps, windowSize), evicted = Math.max(0, steps - windowSize);
    demo.querySelector('[data-duration]').textContent = `${(steps / 12.5).toFixed(1)} seconds`;
    demo.querySelector('[data-full]').textContent = String(sink + steps);
    demo.querySelector('[data-bounded]').textContent = String(sink + recent);
    demo.querySelector('[data-evicted]').textContent = String(evicted);
    demo.querySelector('[data-sink-bar]').style.flexGrow = String(sink);
    demo.querySelector('[data-old-bar]').style.flexGrow = String(evicted);
    demo.querySelector('[data-old-bar]').style.display = evicted ? '' : 'none';
    demo.querySelector('[data-window-bar]').style.flexGrow = String(recent);
    demo.querySelector('[data-demo-note]').textContent = `${sink} prefix positions stay exact. ${recent} recent audio positions stay exact. ${evicted} older positions ${evicted ? 'are discarded by windowing, or folded into the fixed-size gist' : 'have been evicted; both algorithms still see the full history'}.`;
  };
  slider.addEventListener('input', update);
  update();
});
