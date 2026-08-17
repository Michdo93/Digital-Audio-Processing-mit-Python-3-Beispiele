"""
Kapitel 3 - Python und Audio: WAV-Dateien und NumPy-Arrays
================================================================
Demonstriert, wie man Audio in Python als NumPy-Array repraesentiert,
wie das WAV-Dateiformat aufgebaut ist, und wie man mit dem in Python
eingebauten wave-Modul Audiodaten schreibt und wieder liest.
"""
import os
import sys
import wave
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_synthetisch, testsignal_gitarre, zu_16bit_pcm, von_16bit_pcm


def wav_schreiben(pfad: str, signal: np.ndarray, samplerate: int, kanaele: int = 1) -> None:
    """Schreibt ein float64-Signal ([-1, 1]) als 16-Bit-PCM-WAV-Datei,
    ganz ohne externe Bibliothek - nur mit dem in Python eingebauten
    wave-Modul. Das WAV-Format ist im Kern simpel: ein kurzer RIFF-
    Header (Samplerate, Kanalzahl, Bittiefe) gefolgt von den rohen
    PCM-Samples."""
    pcm = zu_16bit_pcm(signal)
    with wave.open(pfad, "wb") as datei:
        datei.setnchannels(kanaele)
        datei.setsampwidth(2)  # 2 Byte = 16 Bit pro Sample
        datei.setframerate(samplerate)
        datei.writeframes(pcm.tobytes())


def wav_lesen(pfad: str) -> tuple:
    """Liest eine WAV-Datei zurueck in ein float64-Array [-1, 1] samt
    Samplerate - die Umkehrung von wav_schreiben()."""
    with wave.open(pfad, "rb") as datei:
        samplerate = datei.getframerate()
        n_frames = datei.getnframes()
        rohbytes = datei.readframes(n_frames)
        pcm = np.frombuffer(rohbytes, dtype=np.int16)
    return samplerate, von_16bit_pcm(pcm)


def stereo_erzeugen(links: np.ndarray, rechts: np.ndarray) -> np.ndarray:
    """Verschraenkt zwei Mono-Kanaele zu einem Stereo-Array. WAV-Dateien
    (und die meisten Audio-Bibliotheken) erwarten interleaved Samples:
    L, R, L, R, L, R, ... statt zweier getrennter Bloecke."""
    n = min(len(links), len(rechts))
    stereo = np.empty(2 * n, dtype=links.dtype)
    stereo[0::2] = links[:n]
    stereo[1::2] = rechts[:n]
    return stereo


if __name__ == "__main__":
    ausgabe_ordner = os.path.dirname(__file__)

    # --- Unser synthetisches Testsignal als WAV schreiben und zurücklesen ---
    sr, signal = testsignal_synthetisch()
    wav_pfad = os.path.join(ausgabe_ordner, "testsignal_synthetisch.wav")
    wav_schreiben(wav_pfad, signal, sr)

    sr_gelesen, signal_gelesen = wav_lesen(wav_pfad)
    max_fehler = np.max(np.abs(signal - signal_gelesen))
    print(f"Geschrieben: {sr} Hz, {len(signal)} Samples")
    print(f"Gelesen:     {sr_gelesen} Hz, {len(signal_gelesen)} Samples")
    print(f"Max. Abweichung nach Schreiben+Lesen (16-Bit-Quantisierung): {max_fehler:.6f}")

    # --- Unser zweites Testsignal: die Karplus-Strong-Gitarre ---
    sr2, gitarre = testsignal_gitarre()
    wav_pfad_gitarre = os.path.join(ausgabe_ordner, "testsignal_gitarre.wav")
    wav_schreiben(wav_pfad_gitarre, gitarre, sr2)
    print(f"\nGitarrenton als WAV geschrieben: {wav_pfad_gitarre}")

    fig1, achsen1 = plt.subplots(2, 1, figsize=(9, 5))
    t1 = np.arange(len(signal)) / sr
    achsen1[0].plot(t1, signal, linewidth=0.5)
    achsen1[0].set_title("Testsignal 1: synthetisch (Akkord + Rauschen + Klick)")
    t2 = np.arange(len(gitarre)) / sr2
    achsen1[1].plot(t2, gitarre, linewidth=0.5)
    achsen1[1].set_title("Testsignal 2: Karplus-Strong-Gitarrenton")
    for a in achsen1:
        a.set_xlabel("Zeit (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(ausgabe_ordner, "kapitel03_testsignale.png"), dpi=120)

    # --- Mono vs. Stereo ---
    dauer_kurz = 0.01
    t_kurz = np.arange(int(sr * dauer_kurz)) / sr
    ton_links = np.sin(2 * np.pi * 440 * t_kurz)
    ton_rechts = np.sin(2 * np.pi * 660 * t_kurz)
    stereo = stereo_erzeugen(ton_links, ton_rechts)

    print(f"\nMono-Kanal Laenge:   {len(ton_links)} Samples")
    print(f"Stereo (interleaved) Laenge: {len(stereo)} Samples (= 2x Mono)")
    print(f"Erste 6 Stereo-Werte (L,R,L,R,L,R): {np.round(stereo[:6], 3)}")

    fig2, ax2 = plt.subplots(figsize=(7, 3))
    ax2.plot(t_kurz * 1000, ton_links, label="Linker Kanal (440 Hz)")
    ax2.plot(t_kurz * 1000, ton_rechts, label="Rechter Kanal (660 Hz)")
    ax2.set_xlabel("Zeit (ms)")
    ax2.set_title("Zwei unabhängige Mono-Kanäle vor dem Verschränken zu Stereo")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(ausgabe_ordner, "kapitel03_stereo.png"), dpi=120)

    print("\nKapitel 3 Demo abgeschlossen, Grafiken und WAV-Dateien gespeichert.")
