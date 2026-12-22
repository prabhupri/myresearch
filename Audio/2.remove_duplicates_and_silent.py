"""
Optimized Duplicate & Silent Track Remover
- Hash-based duplicate detection
- Audio level analysis for silence
- Marks files as USELESS (no deletion)
"""

import os
import numpy as np
import librosa
import hashlib
import json

class AudioCleaner:
    def __init__(self, silence_db=-50, min_dur=0.5):
        self.silence_db = silence_db
        self.min_dur = min_dur
        
    def hash_file(self, path):
        """Fast MD5 hash"""
        try:
            h = hashlib.md5()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            return h.hexdigest()
        except:
            return None
    
    def check_silent(self, audio, sr):
        """Check if audio is silent or too short"""
        rms = np.sqrt(np.mean(audio ** 2))
        db = 20 * np.log10(rms) if rms > 0 else -100
        dur = len(audio) / sr
        return (db < self.silence_db or dur < self.min_dur), db, dur
    
    def mark_useless(self, path):
        """Rename with USELESS_ prefix"""
        try:
            dir_path, filename = os.path.split(path)
            if not filename.startswith("USELESS_"):
                new_path = os.path.join(dir_path, f"USELESS_{filename}")
                os.rename(path, new_path)
                return True
            return False
        except:
            return False
    
    def scan(self, base_path):
        """Scan for duplicates and silent tracks"""
        stats = {'processed': 0, 'duplicates': 0, 'silent': 0, 'marked': 0}
        hash_map = {}
        dup_list = []
        silent_list = []
        
        print("\n" + "="*80)
        print("SCANNING AUDIO FILES")
        print("="*80)
        
        for root, _, files in os.walk(base_path):
            for file in files:
                if file.startswith("USELESS_") or not file.endswith(('.mp3', '.wav')):
                    continue
                
                path = os.path.join(root, file)
                stats['processed'] += 1
                print(f"\n[{stats['processed']}] {file[:60]}")
                
                # Check duplicate
                h = self.hash_file(path)
                if h:
                    if h in hash_map:
                        print(f"  🔄 DUPLICATE → {os.path.basename(hash_map[h])}")
                        dup_list.append({'original': hash_map[h], 'duplicate': path})
                        stats['duplicates'] += 1
                        if self.mark_useless(path):
                            stats['marked'] += 1
                        continue
                    hash_map[h] = path
                
                # Check silence
                try:
                    audio, sr = librosa.load(path, sr=22050, duration=10.0, mono=True)
                    is_silent, db, dur = self.check_silent(audio, sr)
                    
                    if is_silent:
                        print(f"  🔇 SILENT ({db:.1f}dB, {dur:.1f}s)")
                        silent_list.append({'file': path, 'db': float(db), 'dur': float(dur)})
                        stats['silent'] += 1
                        if self.mark_useless(path):
                            stats['marked'] += 1
                    else:
                        print(f"  ✓ Valid ({db:.1f}dB)")
                except Exception as e:
                    print(f"  ⚠️  Error: {str(e)[:40]}")
        
        return stats, dup_list, silent_list
    
    def report(self, stats, dups, silents, output='duplicate_silent_report.json'):
        """Generate report"""
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"\n📊 Processed: {stats['processed']}")
        print(f"🔄 Duplicates: {stats['duplicates']}")
        print(f"🔇 Silent: {stats['silent']}")
        print(f"✓ Marked USELESS: {stats['marked']}")
        
        if dups:
            print(f"\n🔄 Duplicate Files:")
            for d in dups[:5]:
                print(f"  {os.path.basename(d['duplicate'])} → {os.path.basename(d['original'])}")
            if len(dups) > 5:
                print(f"  ... +{len(dups)-5} more")
        
        if silents:
            print(f"\n🔇 Silent Files:")
            for s in silents[:5]:
                print(f"  {os.path.basename(s['file'])} ({s['db']:.1f}dB)")
            if len(silents) > 5:
                print(f"  ... +{len(silents)-5} more")
        
        # Save JSON
        with open(output, 'w') as f:
            json.dump({'stats': stats, 'duplicates': dups, 'silent': silents}, f, indent=2)
        
        print(f"\n✅ Report: {output}")
        print("="*80)

if __name__ == "__main__":
    print("="*80)
    print("AUDIO CLEANER - Duplicate & Silent Remover")
    print("="*80)
    print("\n✓ Finds duplicates (MD5 hash)")
    print("✓ Finds silent tracks (<-50dB)")
    print("✓ Marks as USELESS (no deletion)")
    print("="*80)
    
    if input("\nProceed? (yes/no): ").strip().lower() != 'yes':
        print("❌ Cancelled")
        exit()
    
    cleaner = AudioCleaner(silence_db=-50, min_dur=0.5)
    stats, dups, silents = cleaner.scan("..")
    cleaner.report(stats, dups, silents)
    
    print("\n✅ Done! To restore: remove 'USELESS_' prefix")
