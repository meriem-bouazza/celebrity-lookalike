# Bildquellen für das Poster

## millie_bobby_brown_wikimedia.jpg (in demo_result.png)

- Datei: "Millie Bobby Brown - MBB - 2 - SFMLE - April 30, 2023 at Stranger Fan Meet Limited Edition People
  Convention (cropped).jpg" auf Wikimedia Commons
- URL: https://commons.wikimedia.org/wiki/File:Millie_Bobby_Brown_-_MBB_-_2_-_SFMLE_-_April_30,_2023_at_Stranger_Fan_Meet_Limited_Edition_People_Convention_(cropped).jpg
- Original: https://upload.wikimedia.org/wikipedia/commons/0/05/Millie_Bobby_Brown_-_MBB_-_2_-_SFMLE_-_April_30%2C_2023_at_Stranger_Fan_Meet_Limited_Edition_People_Convention_%28cropped%29.jpg
  (1784 x 2000 px, SHA-1 bda1f9e18d469a3c514160036ca2939a6538af8a). Im Repo liegt die von Commons erzeugte
  Verkleinerung auf 1280 x 1435 px (SHA-1 e97d9d71c20d4d2c93185a7585de1a74032fa430).
- Autor laut Commons: Laviru Koruwakankanamge (https://commons.wikimedia.org/wiki/User:Laviru_Koruwakankanamge),
  eigenes Werk; Ausschnitt aus "Millie Bobby Brown - MBB - 2 - SFMLE - April 30, 2023 at Stranger Fan Meet
  Limited Edition People Convention.jpg"
- Datum: 30.04.2023, Paris (Stranger Fan Meet Limited Edition)
- Lizenz: CC BY 4.0. Auf der Commons-Seite steht {{self|cc-by-4.0}} (https://creativecommons.org/licenses/by/4.0/).
  Am 12.12.2026 auf der Commons-Seite nachgeprüft.
- Heruntergeladen am: 12.12.2026
- Kein Galerie-Foto: Das Foto ist von 2023. Mit dem fertigen Modell ist sein höchster Kosinus zu einem Foto der
  Galerien data/gallery/celeb (595 Fotos) und data/gallery/big (5.643 Fotos) 0,681 (ein Foto von Millie Bobby
  Brown), also kein Duplikat.
- Wofür: Es ersetzt in demo_result.png das Galerie-Foto des Zwillings (Lizenz). Zwilling und % kommen aus der
  Galerie der Demo (data/gallery/celeb, Skala aus data/gallery/big), nicht aus diesem Foto.
- Bildnachweis auf dem Poster: Referenz [10], "L. Koruwakankanamge, Millie Bobby Brown, Paris 2023, Wikimedia
  Commons, CC BY 4.0". Abbildung 5 nennt [10].
- Hinweis: In demo_result.png ist das Foto zugeschnitten und verkleinert.

## example_face.jpg (in demo_result.png und pipeline.png)

- Datei: "Adam Weber portrait at WikiPortraits Studio at SXSW 2025 02.jpg" auf Wikimedia Commons
- URL: https://commons.wikimedia.org/wiki/File:Adam_Weber_portrait_at_WikiPortraits_Studio_at_SXSW_2025_02.jpg
- Original: https://upload.wikimedia.org/wikipedia/commons/0/0c/Adam_Weber_portrait_at_WikiPortraits_Studio_at_SXSW_2025_02.jpg
  (4000 x 6000 px, SHA-1 e5313107ad51fca7448ac8cc59c11236cac34ea0). Im Repo liegt die von Commons erzeugte
  Verkleinerung auf 1280 x 1920 px (SHA-1 8569d106e623421d8ce74c5c6b84567979ff209f).
- Autorin laut Commons: Bea Phi (https://commons.wikimedia.org/wiki/User:Phibeatrice), eigenes Werk
- Datum: 09.03.2025, WikiPortraits-Studio beim SXSW Festival 2025
- Abgebildete Person laut Commons: Mitglied der SXSW-Tontechnik (keine bekannte Person; Kategorie "Unidentified
  men"). Kein Foto aus CelebA, LFW oder Pins. Auf dem Poster (Referenz und Alt-Texte) steht der Name nicht.
- Lizenz: CC BY-SA 4.0. Auf der Commons-Seite steht {{self|cc-by-sa-4.0}}
  (https://creativecommons.org/licenses/by-sa/4.0/). Commons vermerkt Persönlichkeitsrechte ("personality
  rights"): Das Foto entstand im WikiPortraits-Studio, die Person hat sich dafür fotografieren lassen. Am
  12.12.2026 auf der Commons-Seite nachgeprüft.
- Heruntergeladen am: 12.12.2026
- Bildnachweis auf dem Poster: Referenz [9], "Bea Phi, WikiPortraits Studio SXSW 2025, Wikimedia Commons,
  CC BY-SA 4.0". Abbildung 1 und 5 nennen [9].
- Hinweis: In demo_result.png und pipeline.png ist das Foto zugeschnitten und verkleinert, mit Gesichtsbox und 5 Punkten. Eine solche
  Bearbeitung muss nach CC BY-SA 4.0 unter derselben Lizenz weitergegeben werden.

## pipeline.png

- Beispielfoto example_face.jpg mit MTCNN-Box und 5 Punkten und das ausgerichtete Gesicht (112 x 112 px), mit
  scripts/poster/pipeline_figure.py erzeugt (gleicher MTCNN-Code wie die App). Kein Promi-Foto.

## arcface_margin.png

- Eigene Skizze, mit scripts/poster/arcface_margin.py erzeugt. Keine Fotos.

## embeddings_tsne_de.png

- Das t-SNE-Bild aus results/figures/embeddings_tsne.png (eigene Auswertung, CelebA-Testpersonen nur als
  Punkte, keine Fotos). Die drei Plots sind unverändert ausgeschnitten, nur die Titel sind neu und deutsch
  (scripts/poster/tsne_titles.py).

## pipeline_crop.png

- Beschnittene Kopie von pipeline.png: weiße Ränder entfernt, Inhalt unverändert.

## embeddings_tsne_de_crop.png

- Beschnittene Kopie von embeddings_tsne_de.png: weiße Ränder entfernt (auch die Lücken zwischen den drei
  Plots kleiner), Inhalt unverändert (gleiche Punkte, Farben und Titel, kein neuer t-SNE-Lauf).

## Schriften

- Inter (Rasmus Andersson) und Space Grotesk (Florian Karsten), beide SIL Open Font License 1.1.
