"""
楽曲類似度計算モジュール
コサイン類似度を用いて特徴量ベクトル間の類似度を算出する
"""
from typing import List, Tuple, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    2つの特徴量ベクトル間のコサイン類似度を計算する

    Args:
        vec1: 比較元ベクトル
        vec2: 比較先ベクトル
    Returns:
        類似度スコア (-1.0 〜 1.0、1.0が完全一致)
    """
    if vec1.ndim == 1:
        vec1 = vec1.reshape(1, -1)
    if vec2.ndim == 1:
        vec2 = vec2.reshape(1, -1)
    return float(cosine_similarity(vec1, vec2)[0][0])


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """
    ベクトルをL2正規化する (単位ベクトル化)
    スケールが異なる特徴量を比較可能にする
    """
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec  # ゼロベクトルはそのまま返す
    return vec / norm


def find_similar_songs(
    query_vector: np.ndarray,
    songs,
    top_n: int = 5,
    exclude_id: Optional[int] = None,
) -> List[Tuple]:
    """
    クエリベクトルに最も類似した楽曲を検索する

    Args:
        query_vector: 検索クエリの特徴量ベクトル
        songs: 検索対象の Song クエリセット
        top_n: 返す上位件数
        exclude_id: 除外する楽曲ID (同じ曲を結果から除く用途)
    Returns:
        [(Song, 類似度スコア), ...] を類似度の降順で返す
    """
    from .audio_features import features_to_vector

    query_norm = normalize_vector(query_vector)
    results = []

    for song in songs:
        if exclude_id is not None and song.id == exclude_id:
            continue
        if not song.feature_vector:
            continue  # 特徴量未計算の曲はスキップ

        try:
            song_vec = normalize_vector(features_to_vector(song.feature_vector))
            score = compute_similarity(query_norm, song_vec)
            results.append((song, score))
        except Exception:
            continue  # 特徴量が壊れている場合はスキップ

    # 類似度の高い順に並び替えて上位N件を返す
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]
