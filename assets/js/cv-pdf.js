// CV page: draws the pages of the PDF with pdf.js on the site's own background, instead of the
// browser's PDF viewer with its grey frame and toolbar. The text can be selected, copied and found
// with the browser's search, and the links in the PDF work. If pdf.js cannot be loaded, the
// browser's PDF viewer is used as before.
//
// Kept out of the production JavaScript minifier (see jekyll-minifier in _config.yml), which
// does not handle `import()`.
(function () {
  "use strict";

  var box = document.querySelector(".cv-pages");
  if (!box) return;
  var src = box.getAttribute("data-pdf");
  var lib = box.getAttribute("data-pdfjs");
  var done = false;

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

  var pdfjs;
  var pages = [];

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

  function draw() {
    pages.forEach(function (p) {
      var width = p.div.clientWidth;
      if (!width || width === p.width) return;
      p.width = width;
      var scale = width / p.size.width;
      var ratio = window.devicePixelRatio || 1;
      var view = p.page.getViewport({ scale: scale * ratio });
      if (p.task) p.task.cancel();
      p.canvas.width = Math.floor(view.width);
      p.canvas.height = Math.floor(view.height);
      p.task = p.page.render({ canvasContext: p.canvas.getContext("2d"), viewport: view });
      p.task.promise.catch(function () {});

      p.div.style.setProperty("--total-scale-factor", scale);
      p.div.style.setProperty("--scale-round-x", "1px");
      p.div.style.setProperty("--scale-round-y", "1px");
      p.text.textContent = "";
      new pdfjs.TextLayer({
        textContentSource: p.textContent,
        container: p.text,
        viewport: p.page.getViewport({ scale: scale }),
      }).render();
    });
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
      var canvas = document.createElement("canvas");
      canvas.setAttribute("aria-hidden", "true");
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
    draw();

    var timer;
    window.addEventListener("resize", function () {
      clearTimeout(timer);
      timer = setTimeout(draw, 150);
    });
  }

  show().catch(function (error) {
    if (window.console) console.warn("CV: showing the PDF in the browser's viewer instead.", error);
    fallback();
  });
})();
