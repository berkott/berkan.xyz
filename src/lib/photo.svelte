<script lang="ts">
	// width and height are the photo's displayed pixel dimensions. They reserve
	// the photo's space before it loads, so the page does not jump as photos
	// arrive, and they cap the photo so it always fits on screen.
	let {
		src,
		caption,
		alt = caption,
		width = 4000,
		height = 3000
	}: { src: string; caption: string; alt?: string; width?: number; height?: number } = $props();
</script>

<figure class="my-8">
	<a href={src}>
		<img
			{src}
			{alt}
			{width}
			{height}
			loading="lazy"
			decoding="async"
			class="mx-auto mb-2"
			style="max-width: min(100%, {(90 * width) / height}vh)"
		/>
	</a>
	<figcaption class="text-center text-sm text-gray">{caption}</figcaption>
</figure>
