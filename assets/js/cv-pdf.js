// CV page: draws the pages of the PDF with pdf.js on the site's own background, instead of the
// browser's PDF viewer with its grey frame and toolbar. The text can be selected, copied and found
// with the browser's search, and the links in the PDF work.
//
// On wide windows the pages sit in a frame above the footer, one whole page at a time. The size
// can be changed with the controls above the frame (−, a percentage to type, +, Whole page) or by
// pinching / Ctrl-scrolling over it; 100% is the paper's actual size, as in PDF viewers. The
// pages are drawn again at each new size, so the text stays sharp. On phones the page itself can
// be pinched as usual.
//
// If pdf.js cannot be loaded, the browser's PDF viewer is used as before.
// Kept out of the production JavaScript minifier (see jekyll-minifier in _config.yml), which may
// not handle `import()`.
(function () {
  "use strict";

  var box = document.querySelector(".cv-pages");
  if (!box) return;
  var src = box.getAttribute("data-pdf");
  var lib = box.getAttribute("data-pdfjs");
  var controls = document.querySelector(".cv-zoom");
  var done = false;

  var ACTUAL = 96 / 72; // CSS pixels per PDF point at 100%: the paper's actual size
  var MIN_PERCENT = 25;
  var MAX_PERCENT = 400;
  var STEP = 1.25;
  var MAX_PIXELS = 16e6; // per canvas; browsers refuse much larger ones

  var pdfjs;
  var pages = [];
  var fit = true; // the whole page in view; otherwise `scale` holds
  var scale = 1; // CSS pixels per PDF point
  var renderTimer;
  var field = controls && controls.querySelector("input");

  // The browser's own viewer, as before: one whole page fitted to the frame (see _pages/cv.md).
  function fallback() {
    if (done) return;
    done = true;
    box.innerHTML = "";
    var frame = document.createElement("iframe");
    frame.src = src + "#page=1&view=FitV&zoom=page-fit&navpanes=0";
    frame.title = box.getAttribute("aria-label") || "CV";
    frame.width = "100%";
    frame.height = "900";
    frame.style.border = "0";
    box.appendChild(frame);
  }

  // The few rules pdf.js needs for its invisible text layer, from pdfjs-dist/web/pdf_viewer.css.
  // Added from here rather than from the Sass: the production CSS minifier breaks var() inside calc().
  var textLayerCSS =
    ".cv-page .textLayer{position:absolute;inset:0;overflow:clip;opacity:1;line-height:1;text-align:initial;" +
    "letter-spacing:normal;word-spacing:normal;-webkit-text-size-adjust:none;text-size-adjust:none;" +
    "forced-color-adjust:none;transform-origin:0 0;caret-color:CanvasText;z-index:1;--min-font-size:1;" +
    "--text-scale-factor:calc(var(--total-scale-factor) * var(--min-font-size));" +
    "--min-font-size-inv:calc(1 / var(--min-font-size))}" +
    ".cv-page .textLayer :is(span,br){color:transparent;position:absolute;white-space:pre;cursor:text;" +
    "transform-origin:0% 0%;-webkit-user-select:text;user-select:text}" +
    ".cv-page .textLayer>:not(.markedContent),.cv-page .textLayer .markedContent span:not(.markedContent){" +
    "z-index:1;--font-height:0;font-size:calc(var(--text-scale-factor) * var(--font-height));--scale-x:1;" +
    "--rotate:0deg;transform:rotate(var(--rotate)) scaleX(var(--scale-x)) scale(var(--min-font-size-inv))}" +
    ".cv-page .textLayer .markedContent{display:contents}" +
    ".cv-page .textLayer ::selection{background:rgba(38,139,210,.3);color:transparent}" +
    ".cv-page .textLayer br::selection{background:transparent}" +
    ".cv-page .textLayer .endOfContent{display:block;position:absolute;inset:100% 0 0;z-index:0;cursor:default;" +
    "-webkit-user-select:none;user-select:none}" +
    ".cv-page .textLayer.selecting .endOfContent{top:0}";

  // A blank sheet holds the place of the first page while the PDF loads.
  box.innerHTML = '<div class="cv-page"></div>';
  setTimeout(fallback, 15000);

  // On wide windows the pages scroll inside a frame of their own; elsewhere the page scrolls.
  function framed() {
    return getComputedStyle(box).overflowY === "auto";
  }

  // CSS pixels per PDF point for the whole page in view: the height of the frame on wide
  // windows, the width of the column elsewhere.
  function fitScale(p) {
    if (framed()) return box.getBoundingClientRect().height / p.size.height;
    return box.clientWidth / p.size.width;
  }

  function link(url, rect, size) {
    var a = document.createElement("a");
    a.className = "cv-link";
    a.href = url;
    if (!/^mailto:/.test(url)) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    }
    a.title = url.replace(/^mailto:/, "");
    a.style.left = (rect[0] / size.width) * 100 + "%";
    a.style.top = (rect[1] / size.height) * 100 + "%";
    a.style.width = ((rect[2] - rect[0]) / size.width) * 100 + "%";
    a.style.height = ((rect[3] - rect[1]) / size.height) * 100 + "%";
    return a;
  }

  function percent(s) {
    return Math.round((s / ACTUAL) * 100);
  }

  // Sizes the pages for the current frame and zoom. The text layer and the links follow by
  // themselves; the pictures are stretched until they are drawn again a moment later.
  function layout() {
    if (!framed()) fit = true;
    pages.forEach(function (p) {
      var s = fit ? fitScale(p) : scale;
      if (!s || s === p.scale) return;
      p.scale = s;
      p.div.style.width = p.size.width * s + "px";
      p.div.style.height = p.size.height * s + "px";
      p.div.style.setProperty("--total-scale-factor", s);
    });
    if (fit && pages.length) scale = pages[0].scale;
    // Scrolling settles on a page only while whole pages are in view.
    box.style.scrollSnapType = fit ? "" : "none";
    if (controls) {
      controls.querySelector('[data-zoom="out"]').disabled = percent(scale) <= MIN_PERCENT;
      controls.querySelector('[data-zoom="in"]').disabled = percent(scale) >= MAX_PERCENT;
      controls.querySelector('[data-zoom="fit"]').disabled = fit;
      if (document.activeElement !== field) field.value = percent(scale) + "%";
    }
    clearTimeout(renderTimer);
    renderTimer = setTimeout(render, 150);
  }

  // Draws each page at its current size and the screen's pixel density, into a new canvas that
  // replaces the old one when it is ready, so the page never goes blank.
  function render() {
    pages.forEach(function (p) {
      var ratio = window.devicePixelRatio || 1;
      if (p.drawn === p.scale * ratio) return;
      var w = p.size.width * p.scale;
      var h = p.size.height * p.scale;
      var density = Math.min(ratio, Math.sqrt(MAX_PIXELS / (w * h)));
      var view = p.page.getViewport({ scale: p.scale * density });
      var canvas = document.createElement("canvas");
      canvas.setAttribute("aria-hidden", "true");
      canvas.width = Math.floor(view.width);
      canvas.height = Math.floor(view.height);
      if (p.task) p.task.cancel();
      var task = (p.task = p.page.render({ canvasContext: canvas.getContext("2d"), viewport: view }));
      var key = p.scale * ratio;
      task.promise.then(
        function () {
          if (p.task !== task) return;
          p.div.replaceChild(canvas, p.canvas);
          p.canvas = canvas;
          p.drawn = key;
        },
        function () {}
      );
    });
  }

  // Changes the zoom to `next` CSS pixels per point, or to the whole page when `next` is "fit",
  // keeping the point at (x, y) in the window where it is.
  function setZoom(next, x, y) {
    if (!framed()) return;
    if (next !== "fit") {
      next = Math.min(MAX_PERCENT, Math.max(MIN_PERCENT, (next / ACTUAL) * 100)) * (ACTUAL / 100);
      if (!fit && Math.abs(next - scale) < 1e-6) return;
    } else if (fit) return;
    var r = box.getBoundingClientRect();
    if (x === undefined) {
      x = r.left + r.width / 2;
      y = r.top + r.height / 2;
    }
    x -= r.left;
    y -= r.top;
    var fx = (box.scrollLeft + x) / box.scrollWidth;
    var fy = (box.scrollTop + y) / box.scrollHeight;
    fit = next === "fit";
    if (!fit) scale = next;
    layout();
    box.scrollLeft = fx * box.scrollWidth - x;
    box.scrollTop = fy * box.scrollHeight - y;
  }

  function listen() {
    if (controls) {
      controls.hidden = false;
      controls.addEventListener("click", function (event) {
        var button = event.target.closest("button");
        if (!button) return;
        var action = button.getAttribute("data-zoom");
        if (action === "in") setZoom(scale * STEP);
        if (action === "out") setZoom(scale / STEP);
        if (action === "fit") setZoom("fit");
      });

      // A typed percentage takes effect with Enter or on leaving the field; anything else is undone.
      var typed = function () {
        var value = parseFloat(field.value);
        if (value > 0) setZoom((value / 100) * ACTUAL);
        field.value = percent(scale) + "%";
      };
      field.addEventListener("change", typed);
      field.addEventListener("keydown", function (event) {
        if (event.key === "Enter") {
          event.preventDefault();
          typed();
          field.select();
        }
        if (event.key === "Escape") {
          field.value = percent(scale) + "%";
          field.blur();
        }
      });
      field.addEventListener("focus", function () {
        field.select();
      });
      field.addEventListener("blur", function () {
        field.value = percent(scale) + "%";
      });
    }

    // Pinching a trackpad (Chrome, Edge, Firefox) and Ctrl-scrolling arrive as wheel events with ctrlKey.
    box.addEventListener(
      "wheel",
      function (event) {
        if (!event.ctrlKey || !framed()) return;
        event.preventDefault();
        var delta = Math.max(-50, Math.min(50, event.deltaY));
        setZoom(scale * Math.exp(-delta / 100), event.clientX, event.clientY);
      },
      { passive: false }
    );

    // Pinching in Safari.
    var start = 1;
    box.addEventListener("gesturestart", function (event) {
      if (!framed()) return;
      event.preventDefault();
      start = scale;
    });
    box.addEventListener("gesturechange", function (event) {
      if (!framed()) return;
      event.preventDefault();
      setZoom(start * event.scale, event.clientX, event.clientY);
    });

    if (window.ResizeObserver) new ResizeObserver(layout).observe(box);
    window.addEventListener("resize", layout);

    // Moving the window to a screen of another pixel density: draw again for that screen.
    (function watchDensity() {
      if (!window.matchMedia) return;
      var query = matchMedia("(resolution: " + (window.devicePixelRatio || 1) + "dppx)");
      var again = function () {
        query.removeEventListener("change", again);
        render();
        watchDensity();
      };
      query.addEventListener("change", again);
    })();
  }

  async function show() {
    pdfjs = await import(lib + "build/pdf.min.mjs");
    pdfjs.GlobalWorkerOptions.workerSrc = lib + "build/pdf.worker.min.mjs";
    var doc = await pdfjs.getDocument({ url: src, standardFontDataUrl: lib + "standard_fonts/" }).promise;

    for (var n = 1; n <= doc.numPages; n++) {
      var page = await doc.getPage(n);
      var size = page.getViewport({ scale: 1 });
      var div = document.createElement("div");
      div.className = "cv-page";
      div.style.aspectRatio = size.width + " / " + size.height;
      div.style.setProperty("--scale-round-x", "1px");
      div.style.setProperty("--scale-round-y", "1px");
      var canvas = document.createElement("canvas");
      var text = document.createElement("div");
      text.className = "textLayer";
      div.appendChild(canvas);
      div.appendChild(text);
      (await page.getAnnotations()).forEach(function (note) {
        if (note.subtype !== "Link" || !note.url) return;
        var p1 = size.convertToViewportPoint(note.rect[0], note.rect[1]);
        var p2 = size.convertToViewportPoint(note.rect[2], note.rect[3]);
        var rect = [Math.min(p1[0], p2[0]), Math.min(p1[1], p2[1]), Math.max(p1[0], p2[0]), Math.max(p1[1], p2[1])];
        div.appendChild(link(note.url, rect, size));
      });
      pages.push({ page: page, size: size, div: div, canvas: canvas, text: text, textContent: await page.getTextContent() });
    }

    if (done) return;
    done = true;
    var style = document.createElement("style");
    style.textContent = textLayerCSS;
    document.head.appendChild(style);
    box.innerHTML = "";
    pages.forEach(function (p) {
      box.appendChild(p.div);
    });
    layout();
    render();

    // The text layer is laid out once; it follows the page's size through --total-scale-factor.
    pages.forEach(function (p) {
      new pdfjs.TextLayer({
        textContentSource: p.textContent,
        container: p.text,
        viewport: p.page.getViewport({ scale: 2 }),
      }).render();
    });

    listen();
  }

  show().catch(function (error) {
    if (window.console) console.warn("CV: showing the PDF in the browser's viewer instead.", error);
    fallback();
  });
})();
