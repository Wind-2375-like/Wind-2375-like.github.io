// Publications and Blog on wide windows (pages with `fit_screen: true`): the list scrolls inside
// the page and papers and posts keep their own height (see "One screen per page" in _home.scss).
// This script
//   - hides a paper or post that does not fit whole at the bottom of the list, so nothing shows
//     cut off; one that is opened (Abstract, BibTeX) is never hidden;
//   - adds room after the last entry, so that scrolling can end on the start of an entry with
//     the last entries in full view;
//   - brings a paper to the top of the list when its abstract or BibTeX is opened and would not
//     fit below.
// On phones and tablets the list does not scroll by itself and the script leaves it alone.
(function () {
  "use strict";

  var list = document.querySelector(".fit-screen .post-list, .fit-screen .publications");
  if (!list) return;

  // Each entry is a post, or a paper together with the group heading just above it.
  function entries() {
    var items = list.matches(".post-list") ? list.children : list.querySelectorAll("ol.bibliography > li");
    var out = [];
    for (var i = 0; i < items.length; i++) {
      var li = items[i];
      if (li.tagName !== "LI") continue;
      var parts = [li];
      var heading = li.parentElement.previousElementSibling;
      if (!li.previousElementSibling && heading && heading.matches(".pub-group-label")) parts.unshift(heading);
      out.push({ li: li, parts: parts });
    }
    return out;
  }

  function scrolls() {
    return getComputedStyle(list).overflowY === "auto";
  }

  // Where the entry's text ends: the bottom of the item without the space under it.
  function textBottom(li) {
    return li.getBoundingClientRect().bottom - parseFloat(getComputedStyle(li).paddingBottom);
  }

  function setVisible(entry, visible) {
    for (var i = 0; i < entry.parts.length; i++) entry.parts[i].style.visibility = visible ? "" : "hidden";
  }

  function update() {
    var all = entries();
    if (!all.length) return;
    if (!scrolls()) {
      list.style.paddingBottom = "";
      all.forEach(function (e) {
        setVisible(e, true);
      });
      return;
    }

    var box = list.getBoundingClientRect();
    var height = list.clientHeight;
    var offset = function (y) {
      return y - box.top + list.scrollTop;
    };

    // Room after the last entry: the scroll ends on the first entry from which all the rest fit.
    var end = offset(textBottom(all[all.length - 1].li));
    var start = end;
    for (var i = all.length - 1; i >= 0; i--) {
      var top = offset(all[i].parts[0].getBoundingClientRect().top);
      if (end - top > height + 0.5) break;
      start = top;
    }
    list.style.paddingBottom = Math.max(0, Math.round(start + height - end)) + "px";

    all.forEach(function (e) {
      var top = e.parts[0].getBoundingClientRect().top;
      var cut = textBottom(e.li) > box.bottom + 0.5 && top > box.top + 0.5;
      setVisible(e, !cut || !!e.li.querySelector(".hidden.open"));
    });
  }

  var queued = false;
  function queue() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(function () {
      queued = false;
      update();
    });
  }

  list.addEventListener("scroll", queue, { passive: true });
  window.addEventListener("resize", queue);
  window.addEventListener("load", queue);
  if (window.ResizeObserver) {
    var watch = new ResizeObserver(queue);
    watch.observe(list);
    entries().forEach(function (e) {
      watch.observe(e.li);
    });
  }

  // Opening an abstract or BibTeX: if the paper would then run past the bottom, show it from its start.
  list.addEventListener("click", function (event) {
    var link = event.target.closest("a.abstract, a.bibtex");
    if (!link || !scrolls()) return;
    var li = link.closest("li");
    setTimeout(function () {
      if (!li.querySelector(".hidden.open")) return;
      var box = list.getBoundingClientRect();
      var full = li.getBoundingClientRect().top + li.scrollHeight;
      if (full <= box.bottom) return;
      var entry = entries().filter(function (e) {
        return e.li === li;
      })[0];
      list.scrollTop += entry.parts[0].getBoundingClientRect().top - box.top;
    }, 0);
  });

  update();
})();
