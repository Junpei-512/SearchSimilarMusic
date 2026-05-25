"""楽曲アップロード・検索フォーム"""
import os
from django import forms
from .models import Song

# 対応する音声フォーマット
ALLOWED_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.aac'}
ALLOWED_LABEL = 'MP3 / WAV / M4A / AAC'


def _validate_audio_file(file):
    """アップロードされた音声ファイルのフォーマットを検証する"""
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise forms.ValidationError(
            f'非対応のファイル形式です。対応形式: {ALLOWED_LABEL}'
        )
    return file


class SongUploadForm(forms.ModelForm):
    """楽曲登録フォーム"""
    class Meta:
        model = Song
        fields = ['title', 'artist', 'audio_file']
        labels = {
            'title': 'タイトル',
            'artist': 'アーティスト名',
            'audio_file': f'音声ファイル ({ALLOWED_LABEL})',
        }
        widgets = {
            'title': forms.TextInput(attrs={'class': 'form-control', 'placeholder': '例: Bohemian Rhapsody'}),
            'artist': forms.TextInput(attrs={'class': 'form-control', 'placeholder': '例: Queen'}),
            'audio_file': forms.FileInput(attrs={'class': 'form-control', 'accept': '.mp3,.wav,.m4a,.aac'}),
        }

    def clean_audio_file(self):
        return _validate_audio_file(self.cleaned_data.get('audio_file'))


class SearchByFileForm(forms.Form):
    """ファイルアップロードによる類似曲検索フォーム"""
    audio_file = forms.FileField(
        label=f'検索したい音声ファイル ({ALLOWED_LABEL})',
        widget=forms.FileInput(attrs={
            'class': 'form-control',
            'accept': '.mp3,.wav,.m4a,.aac',
        }),
    )
    top_n = forms.IntegerField(
        label='表示件数',
        min_value=1,
        max_value=20,
        initial=5,
        widget=forms.NumberInput(attrs={'class': 'form-control'}),
    )

    def clean_audio_file(self):
        return _validate_audio_file(self.cleaned_data.get('audio_file'))
