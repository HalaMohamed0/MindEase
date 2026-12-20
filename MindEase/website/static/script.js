document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("assessment-form");
  if (form) {
    form.addEventListener("submit", () => {
      const button = form.querySelector(".submit-button");
      if (button) {
        button.disabled = true;
        button.innerHTML = 'Analyzing your answers <span>…</span>';
      }
    });
  }
  const results = document.getElementById("results");
  if (results) results.scrollIntoView({behavior: "smooth", block: "start"});
});
