"""楽曲モデル - メタデータと音声特徴量ベクトルをSQLiteに保存する"""
from django.db import models


class Song(models.Model):
    """楽曲エンティティ"""
    title = models.CharField(max_length=200, verbose_name='タイトル')
    artist = models.CharField(max_length=200, blank=True, default='', verbose_name='アーティスト')
    audio_file = models.FileField(
        upload_to='songs/',
        blank=True,
        verbose_name='音声ファイル',
    )
    duration = models.FloatField(null=True, blank=True, verbose_name='長さ(秒)')

    # 特徴量ベクトルをJSON形式でSQLiteに保存
    # 構造: {'chroma': [...], 'mfcc': [...], 'spectral': [...]}
    feature_vector = models.JSONField(null=True, blank=True, verbose_name='特徴量ベクトル')

    created_at = models.DateTimeField(auto_now_add=True, verbose_name='登録日時')

    class Meta:
        verbose_name = '楽曲'
        verbose_name_plural = '楽曲'
        ordering = ['-created_at']

    def __str__(self) -> str:
        artist_part = f' - {self.artist}' if self.artist else ''
        return f'{self.title}{artist_part}'

    def has_features(self) -> bool:
        """特徴量ベクトルが計算済みかどうか"""
        return self.feature_vector is not None

    def duration_display(self) -> str:
        """再生時間を MM:SS 形式で返す"""
        if self.duration is None:
            return '--:--'
        minutes = int(self.duration) // 60
        seconds = int(self.duration) % 60
        return f'{minutes:02d}:{seconds:02d}'
