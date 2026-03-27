"""
Script de nettoyage et validation des datasets.

Ce script vérifie l'intégrité de tous les fichiers d'images et audio,
détecte les fichiers corrompus, et génère des rapports détaillés.
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import json
from datetime import datetime

from PIL import Image
import numpy as np
import librosa
from tqdm import tqdm

# Ajouter le dossier parent au path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import Config, setup_logger, ProgressLogger, log_dict
from src.utils.config import OUTPUTS_DIR


class DatasetCleaner:
    """Classe pour nettoyer et valider les datasets."""
    
    def __init__(self, output_dir: Path = None):
        """
        Initialise le nettoyeur de datasets.
        
        Args:
            output_dir: Dossier de sortie pour les rapports
        """
        self.logger = setup_logger("DatasetCleaner", "cleaning")
        self.config = Config()
        self.output_dir = output_dir or OUTPUTS_DIR / "cleaning_reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistiques
        self.stats = {
            'images': defaultdict(int),
            'audio': defaultdict(int),
            'corrupted_files': [],
            'invalid_files': []
        }
    
    def check_image(self, image_path: Path) -> Tuple[bool, str]:
        """
        Vérifie qu'une image est valide et non corrompue.
        
        Args:
            image_path: Chemin vers l'image
        
        Returns:
            (is_valid, error_message)
        """
        try:
            # Vérifier l'extension
            if image_path.suffix.lower() not in Config.CLEANING.VALID_IMAGE_EXTENSIONS:
                return False, f"Extension invalide: {image_path.suffix}"
            
            # Vérifier que le fichier existe et n'est pas vide
            if not image_path.exists() or image_path.stat().st_size == 0:
                return False, "Fichier vide ou inexistant"
            
            # Essayer d'ouvrir l'image
            with Image.open(image_path) as img:
                # Vérifier la taille minimale
                if img.size[0] < Config.CLEANING.MIN_IMAGE_SIZE[0] or \
                   img.size[1] < Config.CLEANING.MIN_IMAGE_SIZE[1]:
                    return False, f"Image trop petite: {img.size}"
                
                # Vérifier que l'image peut être chargée complètement
                img.verify()
            
            # Ouvrir à nouveau pour vérifier le contenu (verify ferme l'image)
            with Image.open(image_path) as img:
                img.load()
            
            return True, ""
        
        except Exception as e:
            return False, f"Erreur: {str(e)}"
    
    def check_audio(self, audio_path: Path) -> Tuple[bool, str]:
        """
        Vérifie qu'un fichier audio est valide.
        
        Args:
            audio_path: Chemin vers le fichier audio
        
        Returns:
            (is_valid, error_message)
        """
        try:
            # Vérifier l'extension
            if audio_path.suffix.lower() not in Config.CLEANING.VALID_AUDIO_EXTENSIONS:
                return False, f"Extension invalide: {audio_path.suffix}"
            
            # Vérifier que le fichier existe et n'est pas vide
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                return False, "Fichier vide ou inexistant"
            
            # Essayer de charger l'audio
            y, sr = librosa.load(audio_path, sr=None, duration=1.0)  # Charger 1s pour test
            
            # Vérifier la durée minimale
            duration = librosa.get_duration(y=y, sr=sr)
            if duration < Config.CLEANING.MIN_AUDIO_DURATION:
                return False, f"Audio trop court: {duration}s"
            
            return True, ""
        
        except Exception as e:
            return False, f"Erreur: {str(e)}"
    
    def clean_image_dataset(self, dataset_path: Path, dataset_name: str) -> Dict:
        """
        Nettoie un dataset d'images.
        
        Args:
            dataset_path: Chemin vers le dataset
            dataset_name: Nom du dataset
        
        Returns:
            Dictionnaire de statistiques
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Nettoyage du dataset: {dataset_name}")
        self.logger.info(f"Chemin: {dataset_path}")
        self.logger.info(f"{'='*60}")
        
        if not dataset_path.exists():
            self.logger.warning(f"Le dataset {dataset_name} n'existe pas: {dataset_path}")
            return {}
        
        # Trouver toutes les images
        image_files = []
        for ext in Config.CLEANING.VALID_IMAGE_EXTENSIONS:
            image_files.extend(dataset_path.rglob(f"*{ext}"))
        
        self.logger.info(f"Nombre total de fichiers trouvés: {len(image_files)}")
        
        if len(image_files) == 0:
            self.logger.warning(f"Aucune image trouvée dans {dataset_path}")
            return {}
        
        # Statistiques pour ce dataset
        stats = {
            'total': len(image_files),
            'valid': 0,
            'corrupted': 0,
            'invalid': 0,
            'by_class': defaultdict(int),
            'corrupted_files': []
        }
        
        # Vérifier chaque image
        progress = ProgressLogger(self.logger, len(image_files), f"Vérification {dataset_name}")
        
        for img_path in image_files:
            is_valid, error_msg = self.check_image(img_path)
            
            if is_valid:
                stats['valid'] += 1
                # Compter par classe (dossier parent)
                class_name = img_path.parent.name
                stats['by_class'][class_name] += 1
            else:
                stats['corrupted'] += 1
                stats['corrupted_files'].append({
                    'path': str(img_path.relative_to(dataset_path)),
                    'error': error_msg
                })
                self.logger.warning(f"Fichier corrompu: {img_path.name} - {error_msg}")
            
            progress.update()
        
        progress.complete()
        
        # Logger les résultats
        log_dict(self.logger, {
            'Dataset': dataset_name,
            'Total fichiers': stats['total'],
            'Valides': f"{stats['valid']} ({stats['valid']/stats['total']*100:.1f}%)",
            'Corrompus': f"{stats['corrupted']} ({stats['corrupted']/stats['total']*100:.1f}%)",
            'Classes trouvées': len(stats['by_class'])
        }, title=f"Résultats {dataset_name}")
        
        if stats['by_class']:
            self.logger.info("Distribution par classe:")
            for class_name, count in sorted(stats['by_class'].items()):
                self.logger.info(f"  {class_name}: {count}")
        
        return stats
    
    def clean_audio_dataset(self, dataset_path: Path, dataset_name: str) -> Dict:
        """
        Nettoie un dataset audio.
        
        Args:
            dataset_path: Chemin vers le dataset
            dataset_name: Nom du dataset
        
        Returns:
            Dictionnaire de statistiques
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Nettoyage du dataset audio: {dataset_name}")
        self.logger.info(f"Chemin: {dataset_path}")
        self.logger.info(f"{'='*60}")
        
        if not dataset_path.exists():
            self.logger.warning(f"Le dataset {dataset_name} n'existe pas: {dataset_path}")
            return {}
        
        # Trouver tous les fichiers audio
        audio_files = []
        for ext in Config.CLEANING.VALID_AUDIO_EXTENSIONS:
            audio_files.extend(dataset_path.rglob(f"*{ext}"))
        
        self.logger.info(f"Nombre total de fichiers trouvés: {len(audio_files)}")
        
        if len(audio_files) == 0:
            self.logger.warning(f"Aucun fichier audio trouvé dans {dataset_path}")
            return {}
        
        # Statistiques pour ce dataset
        stats = {
            'total': len(audio_files),
            'valid': 0,
            'corrupted': 0,
            'by_actor': defaultdict(int),
            'corrupted_files': []
        }
        
        # Vérifier chaque fichier audio
        progress = ProgressLogger(self.logger, len(audio_files), f"Vérification {dataset_name}")
        
        for audio_path in audio_files:
            is_valid, error_msg = self.check_audio(audio_path)
            
            if is_valid:
                stats['valid'] += 1
                # Compter par acteur (dossier parent)
                actor_name = audio_path.parent.name
                stats['by_actor'][actor_name] += 1
            else:
                stats['corrupted'] += 1
                stats['corrupted_files'].append({
                    'path': str(audio_path.relative_to(dataset_path)),
                    'error': error_msg
                })
                self.logger.warning(f"Fichier corrompu: {audio_path.name} - {error_msg}")
            
            progress.update()
        
        progress.complete()
        
        # Logger les résultats
        log_dict(self.logger, {
            'Dataset': dataset_name,
            'Total fichiers': stats['total'],
            'Valides': f"{stats['valid']} ({stats['valid']/stats['total']*100:.1f}%)",
            'Corrompus': f"{stats['corrupted']} ({stats['corrupted']/stats['total']*100:.1f}%)",
            'Acteurs trouvés': len(stats['by_actor'])
        }, title=f"Résultats {dataset_name}")
        
        return stats
    
    def clean_all_datasets(self) -> Dict:
        """
        Nettoie tous les datasets du projet.
        
        Returns:
            Dictionnaire complet de statistiques
        """
        self.logger.info("=" * 80)
        self.logger.info("DÉBUT DU NETTOYAGE DE TOUS LES DATASETS")
        self.logger.info("=" * 80)
        
        all_stats = {}
        
        # Nettoyer les datasets vidéo
        self.logger.info("\n" + "=" * 80)
        self.logger.info("DATASETS VIDÉO")
        self.logger.info("=" * 80)
        
        all_stats['fer2013'] = self.clean_image_dataset(
            Config.VIDEO.FER2013_DIR,
            "FER-2013"
        )
        
        all_stats['affectnet'] = self.clean_image_dataset(
            Config.VIDEO.AFFECTNET_DIR,
            "AffectNet"
        )
        
        all_stats['ckplus'] = self.clean_image_dataset(
            Config.VIDEO.CKPLUS_DIR,
            "CK+"
        )
        
        # Nettoyer les datasets audio
        self.logger.info("\n" + "=" * 80)
        self.logger.info("DATASETS AUDIO")
        self.logger.info("=" * 80)
        
        all_stats['ravdess'] = self.clean_audio_dataset(
            Config.AUDIO.RAVDESS_DIR,
            "RAVDESS"
        )
        
        # Sauvegarder le rapport
        self.save_report(all_stats)
        
        # Résumé global
        self.print_global_summary(all_stats)
        
        return all_stats
    
    def save_report(self, stats: Dict):
        """
        Sauvegarde le rapport de nettoyage en JSON.
        
        Args:
            stats: Statistiques à sauvegarder
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"cleaning_report_{timestamp}.json"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"\nRapport sauvegardé: {report_path}")
    
    def print_global_summary(self, all_stats: Dict):
        """
        Affiche un résumé global de tous les datasets.
        
        Args:
            all_stats: Statistiques de tous les datasets
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("RÉSUMÉ GLOBAL")
        self.logger.info("=" * 80)
        
        total_files = 0
        total_valid = 0
        total_corrupted = 0
        
        for dataset_name, stats in all_stats.items():
            if stats:
                total_files += stats.get('total', 0)
                total_valid += stats.get('valid', 0)
                total_corrupted += stats.get('corrupted', 0)
        
        summary = {
            'Total fichiers analysés': total_files,
            'Fichiers valides': f"{total_valid} ({total_valid/total_files*100:.1f}%)" if total_files > 0 else 0,
            'Fichiers corrompus': f"{total_corrupted} ({total_corrupted/total_files*100:.1f}%)" if total_files > 0 else 0,
            'Datasets analysés': len([s for s in all_stats.values() if s])
        }
        
        log_dict(self.logger, summary, title="STATISTIQUES GLOBALES")
        
        if total_corrupted > 0:
            self.logger.warning(
                f"\n⚠️  {total_corrupted} fichiers corrompus détectés. "
                "Consultez le rapport pour plus de détails."
            )
        else:
            self.logger.info("\n✅ Tous les fichiers sont valides!")


def main():
    """Fonction principale."""
    cleaner = DatasetCleaner()
    stats = cleaner.clean_all_datasets()
    return stats


if __name__ == "__main__":
    main()
