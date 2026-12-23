# CogitoLearn — Web Pages in the ELE 261 Workbench

![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-222222?style=for-the-badge&logo=githubpages&logoColor=white)

This folder hosts the static web pages for **CogitoLearn**, an interactive
learning project (lecture upload, answers grounded in the uploaded source,
adaptive quizzes, voice conversation, and a hologram-ready talking avatar),
published through GitHub Pages from the ELE 261 workbench repository.

## Pages in this folder

| Page | Purpose |
| --- | --- |
| [`index.html`](index.html) | Landing page (Arabic, RTL) linking to the avatar and the project |
| [`avatar.html`](avatar.html) | Main talking-avatar page: voice in, voice and text out, hologram display mode |
| [`avatar_live.html`](avatar_live.html) | Live variant of the avatar page |
| [`presentation.html`](presentation.html) | Project presentation page |

Live site: <https://marbdalftah72-spec.github.io/ele261-workbench/cogitolearn/>
Avatar: <https://marbdalftah72-spec.github.io/ele261-workbench/cogitolearn/avatar.html>

## How it works

- Plain HTML, CSS, and JavaScript — no build step. Open any page in a
  browser, or serve the folder with any static file server.
- Speech uses the browser's built-in speech recognition and speech
  synthesis (Arabic and English), so a microphone permission prompt is
  expected on first use.
- The hologram mode is designed for a Pepper's-ghost pyramid placed over a
  phone or tablet screen; the same page also works as a normal chat page.
- The application code lives in the
  [CogitoLearn repository](https://github.com/marbdalftah72-spec/CogitoLearn);
  this folder only carries the published static pages.

## Notes for contributors

- Keep `avatar.html` at this exact path: external materials link to it
  directly, so renaming or moving it would break those links.
- Test voice features on a real phone or tablet before presenting; desktop
  browsers differ in speech-recognition support and voice availability.
