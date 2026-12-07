// The column of pages in the inspector (pdf_view.py), run in the page around this frame. TOLD comes from the server:
// spot (which answer, passage and opening page), page (the number in the page field), box (the chosen passage on
// boxPage, as fractions of the page), mark (where its quote is marked there, if it is), whole (fit the width of the
// column, instead of enlarging to the passage).
// A new spot, or a change of `whole`, opens at the passage; a new page number brings that page into view. The page
// that fills most of the column, once a scroll by the reader comes to rest, goes back into the page field; a press
// anywhere outside the pages sends it at once, so that a button ("Found on page N") never acts on the page before.
(() => {
  const doc = window.parent.document, win = window.parent, me = {};  // me: this script, not the one it replaced
  const REST = 150, SOURCE = 1460, SHARP = 1.5, MOST = 2.5;  // SOURCE: the width the pages are drawn at
  const at = (n) => doc.querySelector(".st-key-pdfp-" + n);
  const field = () => doc.querySelector(".st-key-page-head input[type=number]");

  function inView(sheet) {
    const view = sheet.getBoundingClientRect();
    let best = 0, most = 0;
    sheet.querySelectorAll('[class*="st-key-pdfp-"]').forEach((p) => {
      const r = p.getBoundingClientRect(), seen = Math.min(r.bottom, view.bottom) - Math.max(r.top, view.top);
      if (seen > most) { most = seen; best = +p.className.match(/st-key-pdfp-(\d+)/)[1]; }
    });
    return best;
  }

  function zoom(sheet) {  // the passage across the column, unless that is blurred beyond SHARP or past MOST
    if (TOLD.whole || !TOLD.box) return 1;
    const column = sheet.clientWidth, dpr = win.devicePixelRatio || 1;
    const wanted = 1 / Math.max(TOLD.box[2] - TOLD.box[0] + 0.04, 0.4);
    return Math.max(1, Math.min(wanted, MOST, (SHARP * SOURCE) / (column * dpr)));
  }

  function scrollTo(sheet, n, box, mark) {
    const page = at(n), view = sheet.getBoundingClientRect(), r = page.getBoundingClientRect();
    const top = r.top - view.top + sheet.scrollTop, left = r.left - view.left + sheet.scrollLeft;
    if (!box) sheet.scrollTo({ top: top - 6, left: 0 });
    else {
      const x0 = left + box[0] * r.width, x1 = left + box[2] * r.width;
      const x = x1 - x0 > sheet.clientWidth - 32 ? x0 - 16 : (x0 + x1 - sheet.clientWidth) / 2;
      const y = (mark || box)[1] * r.height;  // the marked words, if they are marked, else the top of the passage
      sheet.scrollTo({ top: top + y - Math.min(60, sheet.clientHeight * 0.15), left: Math.max(0, x) });
    }
    sheet.__rxAt = [sheet.scrollTop, sheet.scrollLeft];  // where this script put it: a scroll elsewhere is the reader's
  }

  function tell(sheet) {  // the page in view into the page field, as if typed and Enter pressed
    win.clearTimeout(sheet.__rxRest);
    sheet.__rxRest = 0;
    const input = field(), n = inView(sheet);
    if (sheet.__rxOwner !== me || !input || !n || +input.value === n || input.disabled) return;
    sheet.__rxTold = n;
    Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype, "value").set.call(input, String(n));
    input.dispatchEvent(new win.Event("input", { bubbles: true }));
    input.dispatchEvent(new win.KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, bubbles: true }));
  }

  function go(tries) {
    const sheet = doc.querySelector(".st-key-sheet"), pages = doc.querySelector(".st-key-pdfpages");
    if (!sheet || !pages || !at(TOLD.page) || at(TOLD.page).offsetHeight < 20) {
      if (tries < 200) setTimeout(() => go(tries + 1), 25);
      return;
    }
    win.clearTimeout(sheet.__rxRest);  // a page the reader scrolled to under the script before: not for this one
    sheet.__rxRest = 0;
    sheet.__rxOwner = me;
    const fresh = sheet.__rxSpot !== TOLD.spot || sheet.__rxWhole !== TOLD.whole;
    const echo = sheet.__rxTold;
    sheet.__rxTold = 0;
    if (fresh) {
      sheet.style.setProperty("--z", zoom(sheet));
      sheet.__rxSpot = TOLD.spot;
      sheet.__rxWhole = TOLD.whole;
      scrollTo(sheet, TOLD.boxPage, TOLD.box, TOLD.mark);
      if (TOLD.page !== TOLD.boxPage) scrollTo(sheet, TOLD.page, null, null);
    } else if (TOLD.page === echo) {
      // the page this script wrote for the reader, coming back: the reader may have scrolled on meanwhile, stay
    } else if (inView(sheet) !== TOLD.page) {
      scrollTo(sheet, TOLD.page, TOLD.page === TOLD.boxPage ? TOLD.box : null, TOLD.mark);
    }
    if (sheet.__rxListen) sheet.removeEventListener("scroll", sheet.__rxListen);
    sheet.__rxListen = () => {
      const [y, x] = sheet.__rxAt || [-9, -9];
      if (Math.abs(sheet.scrollTop - y) < 2 && Math.abs(sheet.scrollLeft - x) < 2) return;  // put there by the script
      sheet.__rxAt = null;
      win.clearTimeout(sheet.__rxRest);
      sheet.__rxRest = win.setTimeout(() => tell(sheet), REST);
    };
    sheet.addEventListener("scroll", sheet.__rxListen, { passive: true });
    if (doc.__rxPress) doc.removeEventListener("pointerdown", doc.__rxPress, true);
    doc.__rxPress = (event) => {  // before a button acts, the page field must say the page in view
      if (sheet.__rxRest && !sheet.contains(event.target)) tell(sheet);
    };
    doc.addEventListener("pointerdown", doc.__rxPress, true);
  }

  go(0);
})();
