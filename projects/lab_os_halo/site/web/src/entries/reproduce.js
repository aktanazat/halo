/* Lab OS reproduce entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/terminal-cast.css';
import '../css/all-stage.css';
import '../css/design.css';
import '../js/site.js';
import '../js/all-stage.js';

const consolePanel = document.querySelector('[data-console]');
if (consolePanel) {
  import('../js/terminal-cast.js').then(({ mountConsole }) => mountConsole(consolePanel)).catch(() => {
    delete document.documentElement.dataset.consoleRoute;
    const list = consolePanel.querySelector('[role="tablist"]');
    if (list) list.hidden = true;
    const notice = document.createElement('p');
    notice.textContent = 'Playback is unavailable. The recording downloads are below.';
    consolePanel.prepend(notice);
  });
}
