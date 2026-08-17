"""
dap_utils.testsignal
----------------------
Stellt allen Kapiteln zwei einheitliche Testsignale zur Verfuegung -
das Audio-Aequivalent zu den Testbildern aus "Digital Image Processing
mit Python 3".

Testsignal 1 -- testsignal_synthetisch(): eine Kombination aus reinen
Sinustoenen (Kammerton A4 = 440 Hz plus zwei Obertoene), einem kurzen
Rauschabschnitt und einem einzelnen Klick (Impuls). Rein synthetisch,
bei jeder Ausfuehrung exakt reproduzierbar, mit bekanntem und damit gut
nachvollziehbarem Frequenzinhalt -- ideal fuer Kapitel, in denen es auf
klare Spektren und eine klar erkennbare Impulsantwort ankommt (z.B.
Fourier-Transformation, Filterentwurf).

Testsignal 2 -- testsignal_gitarre(): eine per Karplus-Strong-Algorithmus
simulierte gezupfte Saite. Klingt wie ein echtes Instrument (natuerlicher
Oberton- und Ausklingverlauf), ist aber zu 100% synthetisch erzeugt --
keine Lizenzfragen, keine externe Datei noetig, exakt reproduzierbar.

Beide Funktionen liefern das Signal als float64-Array im Bereich
[-1, 1] (Konvention wie bei Audio-Software) zusammen mit der
Samplerate in Hz.
"""
from __future__ import annotations
import numpy as np


def testsignal_synthetisch(samplerate: int = 44100, dauer: float = 2.0) -> tuple:
    """Erzeugt ein synthetisches Testsignal aus drei Teilen:

    1. Ein Akkord aus Kammerton A4 (440 Hz) plus den ersten beiden
       Obertoenen (880 Hz, 1320 Hz) mit abnehmender Amplitude - typisch
       fuer einen echten Klang, dessen Obertoene leiser werden, je
       hoeher ihre Frequenz ist.
    2. Ein kurzer Abschnitt weisses Rauschen.
    3. Ein einzelner Klick (ein Sample mit Amplitude 1, alle anderen 0)
       - die Impulsantwort eines Systems auf dieses Signal zeigt direkt
       dessen charakteristisches "Klingeln".

    Returns
    -------
    (samplerate, signal): int, np.ndarray
    """
    n_gesamt = int(samplerate * dauer)
    t = np.arange(n_gesamt) / samplerate

    drittel = n_gesamt // 3

    # Teil 1: Akkord aus Grundton + zwei Obertoenen, mit Ausklingen (Hüllkurve)
    huellkurve = np.exp(-3 * t[:drittel] / dauer)
    akkord = (
        1.0 * np.sin(2 * np.pi * 440 * t[:drittel])
        + 0.5 * np.sin(2 * np.pi * 880 * t[:drittel])
        + 0.25 * np.sin(2 * np.pi * 1320 * t[:drittel])
    ) * huellkurve
    akkord /= np.max(np.abs(akkord))

    # Teil 2: weisses Rauschen
    rng = np.random.default_rng(42)
    rauschen = rng.normal(0, 0.3, drittel)

    # Teil 3: Stille mit einem einzelnen Klick in der Mitte
    rest = n_gesamt - 2 * drittel
    klick_teil = np.zeros(rest)
    klick_teil[rest // 2] = 1.0

    signal = np.concatenate([akkord, rauschen, klick_teil])
    signal = signal / np.max(np.abs(signal))
    return samplerate, signal


def karplus_strong(frequenz: float, dauer: float, samplerate: int = 44100,
                    daempfung: float = 0.995, seed: int = 0) -> np.ndarray:
    """Karplus-Strong-Algorithmus: das einfachste physikalische Modell
    einer gezupften Saite. Ein kurzer Ringpuffer der Laenge
    samplerate/frequenz wird zunaechst mit Rauschen gefuellt (der
    "Zupf") und danach immer wieder auf sich selbst zurueckgefuehrt,
    dabei jedes Mal leicht gedaempft und mit dem jeweils naechsten Wert
    gemittelt (ein simples Tiefpassfilter). Das gemittelte Tiefpassfilter
    sorgt dafuer, dass hohe Frequenzen schneller abklingen als tiefe -
    genau das Verhalten einer echten Saite."""
    ringpuffer_laenge = int(round(samplerate / frequenz))
    rng = np.random.default_rng(seed)
    ringpuffer = rng.uniform(-1, 1, ringpuffer_laenge)

    n_samples = int(samplerate * dauer)
    ausgabe = np.zeros(n_samples)
    for i in range(n_samples):
        aktuelle_position = i % ringpuffer_laenge
        naechste_position = (i + 1) % ringpuffer_laenge
        ausgabe[i] = ringpuffer[aktuelle_position]
        gemittelt = 0.5 * (ringpuffer[aktuelle_position] + ringpuffer[naechste_position])
        ringpuffer[aktuelle_position] = daempfung * gemittelt
    return ausgabe


def testsignal_gitarre(samplerate: int = 44100, dauer: float = 2.0) -> tuple:
    """Erzeugt einen einzelnen, gezupften Gitarrenton (Kammerton A4 =
    440 Hz) per Karplus-Strong-Algorithmus - unser "natuerlich"
    klingendes Testsignal, analog zum Foto-Testbild in der
    Bildverarbeitung, hier aber vollstaendig synthetisch und damit ohne
    jede Lizenzfrage."""
    signal = karplus_strong(frequenz=440.0, dauer=dauer, samplerate=samplerate)
    signal = signal / np.max(np.abs(signal))
    return samplerate, signal


def zu_16bit_pcm(signal: np.ndarray) -> np.ndarray:
    """Wandelt ein float64-Signal im Bereich [-1, 1] in 16-Bit-PCM-
    Integer um (der Standard-Datentyp der meisten WAV-Dateien),
    inklusive Clipping-Schutz."""
    geclippt = np.clip(signal, -1.0, 1.0)
    return (geclippt * 32767).astype(np.int16)


def von_16bit_pcm(signal_int16: np.ndarray) -> np.ndarray:
    """Kehrt zu_16bit_pcm() um: Integer-PCM zurueck in float64 [-1, 1]."""
    return signal_int16.astype(np.float64) / 32767.0
