<p align="center"><img src="assets/icon-1024.png" width="96" alt=""></p>
<h1 align="center">IELTS Study</h1>
<p align="center"><strong>Prepare for IELTS with videos and articles you want to study.</strong></p>
<p align="center"><a href="README.zh-CN.md" lang="zh-CN" hreflang="zh-CN">简体中文</a> | <a href="README.md" lang="en" hreflang="en" aria-current="page">English</a></p>

![IELTS Study player showing phrase-by-phrase subtitles and a synced transcript](assets/readme/listening.png)

*Practise listening with subtitles that follow the recording.*

IELTS Study is a local study app for macOS, Windows, and Linux. Paste a YouTube, Bilibili, TED, or podcast link to start a listening session. Replay a sentence, look up the words you missed, and save them for review.

## What you can do

- **Video listening.** Follow bilingual captions with word-by-word highlighting and key phrases marked for your level. Loop a sentence, pause at its end, change playback speed, or click a word to look it up. A compatible translation API puts each phrase’s translation underneath it; offline, HY-MT1.5-7B’s sentence translation is split between the phrases, so about two thirds of the words get one.
- **Dictation and mistakes.** Listen, type, and compare your answer word by word. The mistakes notebook has three tabs: dictation sentences below 90% similarity, to try again with the original audio; sentences with grammar mistakes from your essays and speaking answers, to rewrite on a review schedule; and reading questions you got wrong, until you get them right. Dictation and reading mistakes can also be deleted. The app can keep the relevant clips when you delete a video.
- **Close reading.** Choose original passages at IELTS 5.5, 6.5 or 7+, with CET-4 and CET-6 material for Chinese-speaking learners. You can also paste your own article, toggle sentence translations, look up words, and save sentences.
- **Reading questions.** Every built-in passage has a set of questions in IELTS formats: True/False/Not Given, matching headings, matching information, sentence completion and multiple choice. CET passages use multiple choice and matching. After you submit, each answer links to the sentence that proves it, and IELTS passages show a rough band. Wrong answers wait in the mistakes notebook until you get them right. An optional API can write questions for articles you paste.
- **Word plan.** Words have two pages, Today and Word list. In Today, choose a word book and how many new words a day (20, 30 or your own number); each day has a fixed set, and the next day starts only when that set is learned and its reviews are done. Spaced repetition brings words back as fill-in-the-blank cards using sentences you saw while studying, with the original audio when available. Word list shows one word per line, with filters by source and status, search and CSV export. Mark a word as known to skip it across the app.
- **Speaking.** Record yourself shadowing a sentence or practise IELTS-style Part 1–3 questions. Shadowing sentences come from your videos, graded passages or saved sentences, picked by difficulty for your speaking band and moving a level up or down every 10 sentences. The score counts the words you got right and how sure the recogniser was of them; each word is coloured clear, barely heard or wrong, and a click plays the original word and then yours. Sentences under 70% come back the next day until you read them at 85%. The Part 2 timer gives a minute to prepare; compare transcripts, pace, pauses, and filler words, and check the transcript's grammar offline. An optional API can give feedback against IELTS speaking criteria.
- **Writing.** Practise Task 1 charts, General Training letters, or Task 2 essays. Use the timer, live word count, and autosaved drafts. Submitting runs an offline grammar check and shows which sentence structures you used. An optional API can give band scores by criterion, highlight sentences to revise, and suggest a rewritten version.
- **Goals and progress.** Take a vocabulary check for a rough band estimate, or enter your level manually. Listening, speaking, reading and writing can each have a current and target band, with the overall band rounded the IELTS way, and practice results give an estimate for each. The daily plan is grouped by skill, with a summary of the week. Today’s plan, the four skills, the level test, stages and quotas, and progress each have their own tab, and the settings they use can be changed there.

## Local tools and optional services

- **Offline translation.** Works without internet or API costs. Every computer gets Argos; lines it is probably wrong about are marked with a “?”. On Apple silicon Macs you can also download Tencent HY-MT1.5-7B in Settings → Models and services → Local translation (16 GB download, 4.3 GB after conversion; Tencent HY Community License, which does not apply in the EU, UK or South Korea). In a blind test on 120 random lines from videos it had never seen, it translated 93% correctly, against 74% for Argos. Its sentence translation is also split between the English phrases in code (using each phrase’s own translation, ECDICT senses and a table of function words); unclear parts stay blank and the whole-sentence translation stays below. On 80 held-out subtitle lines, about 68% of the English words got Chinese, against 15% when only exact phrase matches were marked; of 99 random phrases checked by hand, 82 were right, 10 partly right (a character or two too many or too few) and 6 wrong. It is still not as complete as the API’s phrase pairs.
- **Offline grammar check.** Works on every computer without an API. It looks for the agreement, singular/plural, verb form, tense, article and word-combination mistakes Chinese-speaking candidates make most, gives each a fix and an explanation, and tracks which kinds you make most often. Rules mark only clear mistakes: in a blind test on 747 held-out sentences from the JFLEG learner corpus, 86% of marked mistakes were real (checked by hand) and about 1% of correct sentences were marked, but many mistakes go unmarked.
- **API translation.** A compatible API such as DeepSeek or OpenAI adds a translation under each phrase and AI feedback on speaking and writing. Settings shows the tokens each request used, with an estimated cost for DeepSeek, pages that need an API can set one up in place, and saved keys can be deleted at any time.
- **Dictionary, recognition and read-aloud.** Use the ECDICT offline dictionary, Whisper speech recognition and Kokoro read-aloud. Some resources download on first use. Cloud speech recognition is also supported.
- **Languages.** Choose from 16 languages. Set your interface language separately from the language used for translations and explanations.
- **Phone access.** Enable access on the same Wi-Fi and scan a QR code to review words, practise dictation, or read on your phone.
- **Backups.** Export your study history to ZIP, with videos optional. Restore from a ZIP or schedule daily backups to a folder of your choice.

Local study features work without an IELTS Study account. Cloud features send the text or audio needed for the request to the provider you configure. Playback and dictation can also start from links to individual Apple Podcasts or Xiaoyuzhou episodes and direct audio files.

## Screenshots

<table>
<tr>
<td width="50%"><a href="assets/readme/reading.png"><img src="assets/readme/reading.png" alt="An IELTS-style passage with Chinese translations and marked phrases."></a><br><strong>Close reading</strong><br>Read an IELTS-style passage with sentence translations and key phrases.</td>
<td width="50%"><a href="assets/readme/goals.png"><img src="assets/readme/goals.png" alt="The study goals page with a target band and daily task progress."></a><br><strong>Study goals</strong><br>See your target band, study stage, and daily tasks together.</td>
</tr>
</table>

*Screenshots use demo data. The video still was generated for this example.*

## Quick start

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands in Terminal or PowerShell.

```bash
git clone https://github.com/shi910655-arch/IELTS-study.git
cd IELTS-study
uv run ielts-study
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser. The first launch installs dependencies and downloads the offline dictionary, so give it a few minutes.

### Install with an AI assistant

Copy the entire prompt below to your AI assistant on the computer where you want to install IELTS Study. You can also use it to update an existing installation.

```text
Please install and launch IELTS Study on this computer.
Project repository: https://github.com/shi910655-arch/IELTS-study.git

1. Identify the operating system, then check that Git and uv are available. If either is missing, follow its official installation instructions for this system.
2. If an IELTS Study checkout already exists, use that directory. Check that origin points to the repository above, and check the branch and working tree. On a clean main branch, run git pull --ff-only. If there are local changes or diverging branch histories, leave them in place and tell me. For a new installation, run git clone https://github.com/shi910655-arch/IELTS-study.git, then enter the IELTS-study directory.
3. From the project directory, run uv run ielts-study. The first launch installs dependencies and downloads and verifies an offline dictionary of about 66 MB. This can take several minutes. Keep waiting while the logs or download show progress. Investigate if an explicit error appears or you confirm progress has stopped.
4. Confirm that http://127.0.0.1:8765 opens in the browser, then report the project path and whether the app started. The launch command stays running while the server is active.
5. Installation and local study require no API key. Do not ask me for any API key, access token, password, or verification code during installation.
```

## License

MIT.
