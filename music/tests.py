"""
楽曲類似度検索システム - テストスイート

実行方法:
    python manage.py test music
    python manage.py test music.tests.AudioFeaturesTest  # 特定クラスのみ
"""
import numpy as np
from django.test import TestCase, Client
from django.urls import reverse
from unittest.mock import patch

from .models import Song
from .audio_features import features_to_vector, get_feature_dim
from .similarity import compute_similarity, normalize_vector, find_similar_songs


# ── テスト用ヘルパー ──────────────────────────────────────

def _make_feature_vector(value: float = 0.5) -> dict:
    """指定した値で埋めたダミー特徴量辞書を生成する"""
    return {
        'chroma': [value] * 24,    # 12次元 × 2
        'mfcc': [value] * 26,      # 13次元 × 2
        'spectral': [value] * 6,   # 3次元 × 2
    }


def _create_song(title: str, value: float = 0.5, artist: str = '') -> Song:
    """テスト用の楽曲レコードを作成する"""
    return Song.objects.create(
        title=title,
        artist=artist,
        feature_vector=_make_feature_vector(value),
    )


# ── 特徴量モジュールのテスト ──────────────────────────────

class AudioFeaturesTest(TestCase):
    """audio_features モジュールのユニットテスト"""

    def test_features_to_vector_dimension(self):
        """特徴量ベクトルの次元数が正しいこと (56次元)"""
        vec = features_to_vector(_make_feature_vector())
        self.assertEqual(vec.shape[0], get_feature_dim())
        self.assertEqual(vec.shape[0], 56)

    def test_features_to_vector_dtype(self):
        """特徴量ベクトルの型が float64 であること"""
        vec = features_to_vector(_make_feature_vector())
        self.assertEqual(vec.dtype, np.float64)

    def test_features_to_vector_values(self):
        """特徴量ベクトルの値が正しくコピーされていること"""
        features = _make_feature_vector(1.0)
        vec = features_to_vector(features)
        self.assertTrue(np.all(vec == 1.0))

    def test_extract_features_unsupported_format(self):
        """非対応フォーマットで ValueError が発生すること (librosa呼出し前に弾かれる)"""
        from .audio_features import extract_features
        with self.assertRaises(ValueError):
            extract_features('/tmp/test.ogg')


# ── 類似度計算のテスト ────────────────────────────────────

class SimilarityTest(TestCase):
    """similarity モジュールのユニットテスト"""

    def test_identical_vectors_score_is_one(self):
        """同一ベクトルのコサイン類似度は 1.0"""
        vec = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(compute_similarity(vec, vec), 1.0, places=5)

    def test_orthogonal_vectors_score_is_zero(self):
        """直交ベクトルのコサイン類似度は 0.0"""
        vec1 = np.array([1.0, 0.0])
        vec2 = np.array([0.0, 1.0])
        self.assertAlmostEqual(compute_similarity(vec1, vec2), 0.0, places=5)

    def test_normalize_unit_norm(self):
        """正規化後のベクトルのL2ノルムは 1.0"""
        vec = np.array([3.0, 4.0])
        norm_vec = normalize_vector(vec)
        self.assertAlmostEqual(np.linalg.norm(norm_vec), 1.0, places=5)

    def test_normalize_zero_vector(self):
        """ゼロベクトルを正規化しても変化しないこと"""
        vec = np.zeros(5)
        np.testing.assert_array_equal(normalize_vector(vec), vec)

    def test_find_similar_songs_returns_top_n(self):
        """find_similar_songs が top_n 件以内を返すこと"""
        for i in range(5):
            _create_song(f'曲{i}', value=float(i) * 0.1)

        query_vec = features_to_vector(_make_feature_vector(0.5))
        results = find_similar_songs(query_vec, Song.objects.all(), top_n=3)
        self.assertLessEqual(len(results), 3)

    def test_find_similar_songs_sorted_descending(self):
        """find_similar_songs の結果が類似度の降順であること"""
        _create_song('近い曲', value=0.9)
        _create_song('遠い曲', value=0.0)

        query_vec = features_to_vector(_make_feature_vector(1.0))
        results = find_similar_songs(query_vec, Song.objects.all(), top_n=5)

        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_find_similar_songs_exclude_id(self):
        """exclude_id で指定した曲が結果に含まれないこと"""
        song = _create_song('自分自身', value=1.0)

        query_vec = features_to_vector(song.feature_vector)
        results = find_similar_songs(
            query_vec, Song.objects.all(), top_n=5, exclude_id=song.id
        )
        result_ids = [s.id for s, _ in results]
        self.assertNotIn(song.id, result_ids)

    def test_find_similar_songs_skips_no_features(self):
        """特徴量なしの曲がスキップされること"""
        Song.objects.create(title='特徴量なし曲')
        _create_song('特徴量あり曲', value=0.5)

        query_vec = features_to_vector(_make_feature_vector(0.5))
        results = find_similar_songs(query_vec, Song.objects.all(), top_n=5)
        result_titles = [s.title for s, _ in results]
        self.assertNotIn('特徴量なし曲', result_titles)


# ── モデルのテスト ────────────────────────────────────────

class SongModelTest(TestCase):
    """Song モデルのユニットテスト"""

    def test_str_with_artist(self):
        """アーティストありの文字列表現"""
        song = Song(title='Test Song', artist='Test Artist')
        self.assertEqual(str(song), 'Test Song - Test Artist')

    def test_str_without_artist(self):
        """アーティストなしの文字列表現"""
        song = Song(title='Test Song', artist='')
        self.assertEqual(str(song), 'Test Song')

    def test_has_features_true(self):
        """特徴量ありの場合 True を返すこと"""
        song = Song(feature_vector={'chroma': []})
        self.assertTrue(song.has_features())

    def test_has_features_false(self):
        """特徴量なしの場合 False を返すこと"""
        song = Song(feature_vector=None)
        self.assertFalse(song.has_features())

    def test_duration_display_format(self):
        """再生時間が MM:SS 形式で返されること"""
        song = Song(duration=125.7)
        self.assertEqual(song.duration_display(), '02:05')

    def test_duration_display_none(self):
        """再生時間未設定の場合 '--:--' を返すこと"""
        song = Song(duration=None)
        self.assertEqual(song.duration_display(), '--:--')


# ── ビュー (Web UI) のテスト ──────────────────────────────

class ViewTest(TestCase):
    """ビューの統合テスト"""

    def setUp(self):
        self.client = Client()
        self.song = _create_song('テスト曲', value=0.5, artist='テストアーティスト')

    def test_index_returns_200(self):
        """楽曲一覧ページが正常に表示されること"""
        response = self.client.get(reverse('music:index'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'テスト曲')

    def test_upload_page_returns_200(self):
        """楽曲登録ページが正常に表示されること"""
        response = self.client.get(reverse('music:upload'))
        self.assertEqual(response.status_code, 200)

    def test_search_page_returns_200(self):
        """検索ページが正常に表示されること"""
        response = self.client.get(reverse('music:search_by_file'))
        self.assertEqual(response.status_code, 200)

    def test_search_by_id_returns_200(self):
        """ID指定の検索ページが正常に表示されること"""
        response = self.client.get(
            reverse('music:search_by_id', args=[self.song.id])
        )
        self.assertEqual(response.status_code, 200)

    def test_search_by_id_not_found(self):
        """存在しないIDで404が返ること"""
        response = self.client.get(
            reverse('music:search_by_id', args=[99999])
        )
        self.assertEqual(response.status_code, 404)


# ── JSON API のテスト ─────────────────────────────────────

class ApiTest(TestCase):
    """JSON API のテスト"""

    def setUp(self):
        self.client = Client()
        self.song = _create_song('API テスト曲', value=0.7)

    def test_api_songs_returns_json(self):
        """楽曲一覧APIがJSONを返すこと"""
        response = self.client.get(reverse('music:api_songs'))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'application/json')
        data = response.json()
        self.assertIn('songs', data)

    def test_api_search_by_id_returns_results(self):
        """ID検索APIが results フィールドを返すこと"""
        response = self.client.get(
            reverse('music:api_search_by_id', args=[self.song.id])
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('results', data)
        self.assertIn('query', data)

    def test_api_search_by_id_not_found(self):
        """存在しないIDで404が返ること"""
        response = self.client.get(
            reverse('music:api_search_by_id', args=[99999])
        )
        self.assertEqual(response.status_code, 404)
