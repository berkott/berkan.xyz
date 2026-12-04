<script>
  import Photo from '$lib/photo.svelte';

  const folder = '/images/philadelphiaFromTheSouthStreetBridge';
  const alt = 'Philadelphia from the South Street Bridge';
</script>

# Philadelphia from the South Street Bridge

<Photo src="{folder}/IMG_20261202_163528_089.jpg" caption="2026.12.02" {alt} />
<Photo src="{folder}/IMG_20261202_163009_879.jpg" caption="2026.12.02" {alt} />
<Photo src="{folder}/IMG_20261201_115214_997.jpg" caption="2026.12.01" {alt} />
<Photo src="{folder}/IMG_20261130_082030_388.jpg" caption="2026.11.30" {alt} />
<Photo src="{folder}/IMG_20261124_175355_174.jpg" caption="2026.11.24" {alt} />
<Photo src="{folder}/IMG_20261124_175351_533.jpg" caption="2026.11.24" {alt} />
<Photo src="{folder}/IMG_20261123_075617_907.jpg" caption="2026.11.23" {alt} />
<Photo src="{folder}/IMG_20261123_075118_528.jpg" caption="2026.11.23" {alt} />
<Photo src="{folder}/IMG_20261123_075112_437.jpg" caption="2026.11.23" {alt} />
<Photo src="{folder}/IMG_20261106_102932_854.jpg" caption="2026.11.06" {alt} />
<Photo src="{folder}/IMG_20261105_202559_087.jpg" caption="2026.11.05" {alt} />
<Photo src="{folder}/IMG_20261029_094200_797.jpg" caption="2026.10.29" {alt} />
<Photo src="{folder}/IMG_20261027_192918_156.jpg" caption="2026.10.27" {alt} />
<Photo src="{folder}/IMG_20261027_192814_108.jpg" caption="2026.10.27" {alt} />
<Photo src="{folder}/IMG_20261022_195042_362.jpg" caption="2026.10.22" {alt} />
<Photo src="{folder}/IMG_20261022_194724_454.jpg" caption="2026.10.22" {alt} />
<Photo src="{folder}/IMG_20261020_183622_828.jpg" caption="2026.10.20" {alt} />
<Photo src="{folder}/IMG_20261020_183306_270.jpg" caption="2026.10.20" {alt} />
<Photo src="{folder}/IMG_20261017_175539_598.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261017_175358_877.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261017_175356_958.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261017_175208_475.jpg" caption="2026.10.17" width={3000} height={4000} {alt} />
<Photo src="{folder}/IMG_20261017_175203_330.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261017_175158_531.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261017_175155_668.jpg" caption="2026.10.17" width={3000} height={4000} {alt} />
<Photo src="{folder}/IMG_20261017_175152_023.jpg" caption="2026.10.17" {alt} />
<Photo src="{folder}/IMG_20261016_121913_215.jpg" caption="2026.10.16" {alt} />
<Photo src="{folder}/IMG_20261015_182148_028.jpg" caption="2026.10.15" {alt} />

<!-- Photos before 2026.10.15 are held back for now. Their files are in .gitignore.
<Photo src="{folder}/IMG_20261013_104643_529.jpg" caption="2026.10.13" width={3000} height={4000} {alt} />
<Photo src="{folder}/IMG_20261013_104640_232.jpg" caption="2026.10.13" {alt} />
<Photo src="{folder}/IMG_20261009_092338_699.jpg" caption="2026.10.09" {alt} />
<Photo src="{folder}/IMG_20261008_173752_511.jpg" caption="2026.10.08" {alt} />
<Photo src="{folder}/IMG_20261008_092323_544.jpg" caption="2026.10.08" {alt} />
<Photo src="{folder}/IMG_20261007_175828_595.jpg" caption="2026.10.07" {alt} />
<Photo src="{folder}/IMG_20261007_175757_666.jpg" caption="2026.10.07" {alt} />
<Photo src="{folder}/IMG_20261007_085446_284.jpg" caption="2026.10.07" {alt} />
<Photo src="{folder}/IMG_20261005_181743_356.jpg" caption="2026.10.05" {alt} />
<Photo src="{folder}/IMG_20261001_185320_334.jpg" caption="2026.10.01" {alt} />
<Photo src="{folder}/IMG_20261001_185304_649.jpg" caption="2026.10.01" {alt} />
<Photo src="{folder}/IMG_20260903_193958_799.jpg" caption="2026.09.03" {alt} />
<Photo src="{folder}/IMG_20260729_195430_028.jpg" caption="2026.07.29" {alt} />
<Photo src="{folder}/IMG_20260724_083513_320.jpg" caption="2026.07.24" {alt} />
<Photo src="{folder}/IMG_20260723_080128_557.jpg" caption="2026.07.23" {alt} />
<Photo src="{folder}/IMG_20260722_071446_180.jpg" caption="2026.07.22" {alt} />
<Photo src="{folder}/IMG_20260722_071442_609.jpg" caption="2026.07.22" {alt} />
<Photo src="{folder}/IMG_20260722_071439_264.jpg" caption="2026.07.22" {alt} />
<Photo src="{folder}/IMG_20260608_203058_723.jpg" caption="2026.06.08" {alt} />
<Photo src="{folder}/IMG_20260608_203054_469.jpg" caption="2026.06.08" {alt} />
<Photo src="{folder}/IMG_20260608_203047_936.jpg" caption="2026.06.08" {alt} />
<Photo src="{folder}/IMG_20260420_200745_454.jpg" caption="2026.04.20" {alt} />
<Photo src="{folder}/IMG_20260224_181351_028.jpg" caption="2026.02.24" {alt} />
<Photo src="{folder}/IMG_20260224_181329_873.jpg" caption="2026.02.24" {alt} />
<Photo src="{folder}/IMG_20260127_094733_893.jpg" caption="2026.01.27" {alt} />
<Photo src="{folder}/IMG_20251216_121759_966.jpg" caption="2025.12.16" width={3000} height={4000} {alt} />
<Photo src="{folder}/IMG_20251216_121639_973.jpg" caption="2025.12.16" {alt} />
<Photo src="{folder}/IMG_20251216_121636_946.jpg" caption="2025.12.16" {alt} />
<Photo src="{folder}/IMG_20251214_155920_271.jpg" caption="2025.12.14" {alt} />
<Photo src="{folder}/IMG_20251214_155918_336.jpg" caption="2025.12.14" {alt} />
<Photo src="{folder}/IMG_20251214_155914_652.jpg" caption="2025.12.14" {alt} />
<Photo src="{folder}/IMG_20251110_185202_210.jpg" caption="2025.11.10" {alt} />
<Photo src="{folder}/IMG_20251109_152905_720.jpg" caption="2025.11.09" {alt} />
<Photo src="{folder}/IMG_20251109_152756_085.jpg" caption="2025.11.09" {alt} />
<Photo src="{folder}/IMG_20251103_103840_322.jpg" caption="2025.11.03" {alt} />
<Photo src="{folder}/IMG_20250918_092748_465.jpg" caption="2025.09.18" {alt} />
<Photo src="{folder}/IMG_20250918_092741_792.jpg" caption="2025.09.18" width={3000} height={4000} {alt} />
<Photo src="{folder}/IMG_20250821_195411_666.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195409_639.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195403_950.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195401_680.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195358_402.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195355_543.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_195221_312.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_194938_520.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_194932_914.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250821_080828_088.jpg" caption="2025.08.21" {alt} />
<Photo src="{folder}/IMG_20250820_153028_630.jpg" caption="2025.08.20" {alt} />
<Photo src="{folder}/IMG_20250820_153025_360.jpg" caption="2025.08.20" width={3000} height={4000} {alt} />
-->
