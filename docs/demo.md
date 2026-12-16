# The demo

The demo (for the KI-Con) is a simple flow with two screens, in simple German or simple English (#128). How to start it: [README](../README.md#try-the-demo) and [reproduce.md](reproduce.md#8-demo-laptop).

![Start screen of the demo](images/demo_start.png)

## Language

- It opens in German. A small switch "DE | EN" in the header, right of "Your photo is not saved", changes all texts on both screens at once (also the page title, the face guide, the notes and the screen reader labels).
- A switch keeps the result on screen, the model and the face points, and does not search again. "Try again" keeps the language; a reload starts in German again.
- Gradio's own small texts stay in English. The English texts are quoted below.

## 1. Start screen

- One column, centered in the window below the header, that fits on one screen without scrolling (1366 x 768 and 1920 x 1080; on a phone it stacks).
- A small title "Who is it?" in the header, "Which celebrity do you look like?" and what the demo does.
- The webcam preview, as big as the window allows. It fills a rounded box with a dashed face-shaped oval in the middle and the label "Put your face here" above it. It starts when the page opens; the browser asks for the camera once.
- A big "Take a photo" button with a small "or upload a photo" next to it.
- At the bottom a short guide in three steps, each with a small icon: "1 Take a photo", "2 See your celebrity twin and pick one", "3 Take a selfie with your celebrity" (not clickable; a note like "No face found" takes its place).
- "Take a photo" counts down 3 - 2 - 1 on the preview, then takes the photo and opens the result.
- If no face is found (in a photo or an upload), the demo stays on the start screen and says "No face found. Try again with your face in the middle."
- There is no live mode any more: it froze after it found a face, so the KI-Con uses a photo.

## 2. Result screen (face-off)

- Your photo and your celebrity twin side by side, the same size, with the % circle between them and the twin's name below.
- Next to it the places 2 to 4 of the same gallery, sorted by %, so the twin always has the highest %.
- A tap on one of them (mouse or keyboard) puts that person in the twin's place, and the twin goes into the list.
- "Try again" goes back to the start screen with the camera ready.
- "What does our own model say?" switches to our model (if `ours.npz` in every gallery folder it uses exists) and back. One search finds the results of both, so the button only changes what is shown.
- "Show face points" draws the face points on the result screen.

## Privacy and browsers

- A camera photo is only kept in memory, never saved to disk. An uploaded photo is deleted when the next photo comes in (at the latest after 10 minutes), and Gradio's run history in the browser is off.
- The camera works in every browser that allows webcams for the page (Edge, Chrome, Firefox); it needs `localhost` or HTTPS. Without a webcam, use "or upload a photo".

## Photos of the look-alikes

- The look-alikes are shown as their original photos (`source_path` in the `meta.csv` of the aligned folder, read from the repo folder or from `data/celeb_raw/`), so start the demo from the repo folder.
- If an original is missing, the demo shows the 112 x 112 crop instead. The matching always uses the crops.

## Look-alike scale

Each look-alike shows a %: 0 % = the median score of two strangers, 100 % = the 90th percentile of two photos of the same person, in between on a straight line, and clipped to 0 to 100. The score of a person is the cosine similarity of your photo with their best single gallery photo. The demo uses one scale per model, the scale of the big gallery (`data/gallery/big/<model>_scale.json`), so the % values are the same as before the big gallery was taken off the page. Without that file, the demo shows the raw score. The scale is a guide, not a probability: it comes from pairs of gallery photos, and your photo is not a gallery photo.
