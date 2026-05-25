"""
音声特徴量抽出モジュール
Chromagram・MFCC・スペクトル特徴量をベクトル化する
"""
import os
import numpy as np

# 対応する音声フォーマット
SUPPORTED_FORMATS = {'.mp3', '.wav', '.m4a', '.aac', '.flac'}

# 特徴量の次元数設定
N_MFCC = 13     # MFCCの次元数
N_CHROMA = 12   # クロマグラムの次元数 (音階12種)


def extract_features(file_path: str) -> dict:
    """
    音声ファイルから特徴量を抽出する

    Args:
        file_path: 音声ファイルのパス
    Returns:
        特徴量を格納した辞書 (chroma, mfcc, spectral, duration)
    Raises:
        ValueError: 非対応フォーマットまたは空ファイル
        RuntimeError: 読み込み失敗
    """
    import librosa

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"非対応フォーマット: {ext}。対応: {', '.join(SUPPORTED_FORMATS)}")

    try:
        # 最大60秒・モノラル・22050Hzで読み込む
        y, sr = librosa.load(file_path, sr=22050, mono=True, duration=60.0)
    except Exception as e:
        raise RuntimeError(f"音声ファイルの読み込みに失敗しました: {e}")

    if len(y) == 0:
        raise ValueError("音声データが空です")

    return {
        'duration': float(librosa.get_duration(y=y, sr=sr)),
        'chroma': _extract_chroma(y, sr),
        'mfcc': _extract_mfcc(y, sr),
        'spectral': _extract_spectral(y, sr),
    }


def _extract_chroma(y: np.ndarray, sr: int) -> list:
    """
    クロマグラム特徴量を抽出する (12音階 × 平均+標準偏差 = 24次元)
    音楽の和声・調性を表現する特徴量
    """
    import librosa
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=N_CHROMA)
    # 時間方向に集約 (平均・標準偏差)
    return np.concatenate([chroma.mean(axis=1), chroma.std(axis=1)]).tolist()


def _extract_mfcc(y: np.ndarray, sr: int) -> list:
    """
    MFCC特徴量を抽出する (13次元 × 平均+標準偏差 = 26次元)
    音色・音質を表現する最重要特徴量
    """
    import librosa
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).tolist()


def _extract_spectral(y: np.ndarray, sr: int) -> list:
    """
    スペクトル特徴量を抽出する (重心・ロールオフ・ZCR × 平均+標準偏差 = 6次元)
    音の明るさ・鋭さを表現する特徴量
    """
    import librosa
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)   # 音の重心周波数
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)     # 高周波成分の割合
    zcr = librosa.feature.zero_crossing_rate(y)                # ゼロ交差率(ノイズ度)

    return [
        float(centroid.mean()), float(centroid.std()),
        float(rolloff.mean()), float(rolloff.std()),
        float(zcr.mean()), float(zcr.std()),
    ]


def features_to_vector(features: dict) -> np.ndarray:
    """
    特徴量辞書を1次元のnumpy配列に変換する
    chroma(24) + mfcc(26) + spectral(6) = 合計56次元
    """
    parts = [features['chroma'], features['mfcc'], features['spectral']]
    return np.array([v for part in parts for v in part], dtype=np.float64)


def get_feature_dim() -> int:
    """特徴量ベクトルの次元数を返す"""
    return N_CHROMA * 2 + N_MFCC * 2 + 6  # 56次元


# クロマグラムの音階ラベル (♯/♭ 併記)
CHROMA_LABELS = [
    'C', 'C♯/D♭', 'D', 'D♯/E♭', 'E',
    'F', 'F♯/G♭', 'G', 'G♯/A♭', 'A', 'A♯/B♭', 'B',
]


def format_features_for_display(feature_vector: dict) -> dict:
    """
    DB保存済みの特徴量辞書をグラフ・表示用に整形する

    Returns:
        chroma_*:  12音階ごとの平均・標準偏差・エネルギー順位・支配音階
        mfcc_*:    MFCCの各係数の平均・標準偏差
        spectral:  スペクトル特徴量 (重心・ロールオフ・ZCR)
    """
    chroma = feature_vector['chroma']
    mfcc = feature_vector['mfcc']
    sp = feature_vector['spectral']

    chroma_mean = [round(v, 4) for v in chroma[:N_CHROMA]]
    chroma_std  = [round(v, 4) for v in chroma[N_CHROMA:]]

    # 平均エネルギーの高い順に音階を並び替えて順位を付ける
    sorted_idx = sorted(range(N_CHROMA), key=lambda i: chroma_mean[i], reverse=True)
    chroma_rank = [0] * N_CHROMA
    for rank, idx in enumerate(sorted_idx):
        chroma_rank[idx] = rank + 1

    return {
        'chroma_labels': CHROMA_LABELS,
        'chroma_mean': chroma_mean,
        'chroma_std': chroma_std,
        'chroma_rank': chroma_rank,
        'dominant_note': CHROMA_LABELS[sorted_idx[0]],
        'top3_notes': [CHROMA_LABELS[i] for i in sorted_idx[:3]],
        'mfcc_labels': [f'MFCC{i + 1}' for i in range(N_MFCC)],
        'mfcc_mean': [round(v, 3) for v in mfcc[:N_MFCC]],
        'mfcc_std': [round(v, 3) for v in mfcc[N_MFCC:]],
        'spectral': {
            'centroid_mean': round(sp[0], 1),
            'centroid_std': round(sp[1], 1),
            'rolloff_mean': round(sp[2], 1),
            'rolloff_std': round(sp[3], 1),
            'zcr_mean': round(sp[4], 5),
            'zcr_std': round(sp[5], 5),
        },
    }
