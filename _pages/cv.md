---
layout: cv
permalink: /cv/
title: CV
nav: true
nav_order: 3
fit_screen: true
cv_pdf: Yiyang_Feng.pdf
description: Last updated November 2026.
---

<p class="cv-bar">
  <a href="../assets/pdf/Yiyang_Feng.pdf">Download the PDF</a>
  <span class="cv-zoom" hidden><button type="button" data-zoom="out" aria-label="Zoom out">−</button><input type="text" inputmode="decimal" size="4" aria-label="Zoom, in percent of the actual size" title="Type a size, e.g. 150%"><button type="button" data-zoom="in" aria-label="Zoom in">+</button><button type="button" data-zoom="fit">Whole page</button></span>
</p>

<!-- The pages of the PDF are drawn by assets/js/cv-pdf.js (pdf.js, from jsDelivr) on the site's own
     background, one whole page at a time on wide windows, with zoom. Without JavaScript, or if pdf.js cannot be
     loaded, the browser's own PDF viewer shows it instead: view=FitV is read by Chrome and Edge,
     zoom=page-fit by Firefox, and navpanes=0 keeps the thumbnail sidebar closed. -->
<div class="cv-pages" data-pdf="{{ page.cv_pdf | prepend: '/assets/pdf/' | relative_url }}" data-pdfjs="https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/" aria-label="CV of Yiyang Feng">
<noscript><iframe src="{{ page.cv_pdf | prepend: '/assets/pdf/' | relative_url }}#page=1&view=FitV&zoom=page-fit&navpanes=0" title="CV of Yiyang Feng" width="100%" height="900" frameborder="no" border="0" marginwidth="0" marginheight="0"></iframe></noscript>
</div>
