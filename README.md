# Digital Audio Processing mit Python 3 Beispiele

Begleit-Repository zum Buch **"Digital Audio Processing mit Python 3"**
(Schwesterband zu "Digital Image Processing mit Python 3").

Jedes Kapitel des Buchs hat hier einen eigenen Themenordner
(`NN_thema/`), der genau eine eigenständige, vollständig lauffähige
Python-Datei enthält – unabhängig von allen anderen Kapiteln
ausführbar. Jede Datei erklärt im Docstring kurz, worum es geht, und
erzeugt beim Ausführen die Abbildungen (und, wo relevant, WAV-Dateien),
die auch im Buch zu finden sind.

## Verwendung

```bash
git clone https://github.com/Michdo93/Digital-Audio-Processing-mit-Python-3-Beispiele.git
cd Digital-Audio-Processing-mit-Python-3-Beispiele
pip install -r requirements.txt

# Beispiel: Kapitel 7 (Faltung) ausführen
python3 07_faltung/kapitel07_faltung.py
```

Jedes Skript legt seine erzeugten Abbildungen (und ggf. WAV-Dateien)
direkt neben sich selbst im jeweiligen Themenordner ab.

## Aufbau

- `NN_thema/` – ein Ordner pro Buchkapitel, `NN` ist die Kapitelnummer
  (01–38), `thema` ein sprechender Kurzname.
- `dap_utils/` – gemeinsam genutzte Hilfsfunktionen: die beiden
  einheitlichen, vollständig synthetischen Testsignale
  (`testsignal_synthetisch`, `testsignal_gitarre`) sowie PCM-Hilfs-
  funktionen, die in den meisten Kapiteln verwendet werden.

## Testsignale

Anders als beim Schwesterbuch zur Bildverarbeitung (das ein reales
Testfoto verwendet) kommt dieses Buch bewusst **ohne externe
Audiodatei** aus – jede Lizenzfrage entfällt dadurch von vornherein.
Beide Testsignale werden bei jedem Aufruf frisch und reproduzierbar
berechnet:

- **`testsignal_synthetisch()`** – ein ausklingender Akkord (440/880/
  1320 Hz) gefolgt von einem Rauschabschnitt und einem einzelnen Klick.
- **`testsignal_gitarre()`** – eine per Karplus-Strong-Algorithmus
  physikalisch simulierte gezupfte Saite.

Die zugehörige WAV-Datei entsteht erst beim Ausführen von Kapitel 3
(Lesen/Schreiben von WAV-Dateien) – vorher bleibt alles ein reines
NumPy-Array.

## Philosophie

Alle Algorithmen sind bewusst **von Grund auf** mit NumPy umgesetzt,
nicht mit fertigen Signalverarbeitungsbibliotheken (`scipy.signal`,
`librosa`, `pydub` o. ä.) – das Ziel ist zu verstehen, *wie* die
Verfahren funktionieren, nicht nur, wie man eine Bibliotheksfunktion
aufruft. `numpy.fft` wird als gegebener Baustein genutzt (eine eigene
FFT-Implementierung wird in Kapitel 11 zusätzlich zu Lernzwecken
hergeleitet); für reines Lesen/Schreiben von WAV-Dateien genügt das in
Python eingebaute `wave`-Modul. Matplotlib wird ausschließlich zur
Darstellung verwendet.

## Lizenz

TODO: Lizenz ergänzen.
