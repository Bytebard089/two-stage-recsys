(function waitForPlanks(tries = 0) {
  // The planks slide out when the section scrolls into view, so their difference in length is what moves.
  const planks = document.querySelector(".rs-planks");
  if (!planks) {
    if (tries < 200) requestAnimationFrame(() => waitForPlanks(tries + 1));
    return;
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
    planks.classList.add("is-in");
    return;
  }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { planks.classList.add("is-in"); io.disconnect(); }
  }, { threshold: 0.35 });
  io.observe(planks);
})();
