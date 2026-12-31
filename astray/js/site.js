// Astray website. Change the price or the colors here and the whole page follows.
// Each color needs three pictures in img/: bike-ID.webp, on-ID.webp and strip-ID.webp.
const PRICE = 159;
const COLORS = [
  { id: 'black', name: 'Black', hex: '#1c1d1f' },
  { id: 'dark_gray', name: 'Dark gray', hex: '#55595e' },
  { id: 'light_gray', name: 'Light gray', hex: '#b4b7b9' },
  { id: 'white', name: 'White', hex: '#efefec' },
  { id: 'blue', name: 'Blue', hex: '#1f4e9e' },
  { id: 'sky_blue', name: 'Sky blue', hex: '#6fa8cf' },
  { id: 'green', name: 'Green', hex: '#1f6b3f' },
  { id: 'olive', name: 'Olive', hex: '#5f6340' },
  { id: 'red', name: 'Red', hex: '#b5262b' },
  { id: 'orange', name: 'Orange', hex: '#e8692a' }
];

$(function () {
  const picked = { bike: 'blue', astray: 'red' };
  const find = id => COLORS.find(c => c.id === id);

  $('.price').text('$' + PRICE);
  $('#count').text(COLORS.length);

  // Remember the visitor's last choice in their own browser.
  try {
    const saved = JSON.parse(localStorage.getItem('astray-colors')) || {};
    for (const key in picked) if (find(saved[key])) picked[key] = saved[key];
  } catch (e) { /* storage can be blocked; the defaults still work */ }

  // Draw one round button per color, in both rows.
  $('#bike, #astray').each(function () {
    const group = this.id;
    $(this).find('.dots').append(COLORS.map(c =>
      $('<label>').attr('title', c.name).append(
        $('<input type="radio">').attr({ name: group, id: group + '-' + c.id, value: c.id, 'aria-label': c.name }),
        $('<span>').css('background', c.hex)
      )));
  });

  // Load the new picture first, then swap it in, so the bike never blinks.
  function swap(img, src) {
    const $img = $(img);
    if ($img.attr('src') === src) { $img.data('want', src); return; }
    $img.data('want', src);
    const next = new Image();
    next.onload = () => { if ($img.data('want') === src) $img.attr('src', src); };
    next.src = src;
  }

  function show() {
    const bike = find(picked.bike), astray = find(picked.astray), same = bike === astray;
    $('#bike-' + bike.id + ', #astray-' + astray.id).prop('checked', true);
    $('#bike legend b').text(bike.name);
    $('#astray legend b').text(astray.name);
    swap('#bikePic', 'img/bike-' + bike.id + '.webp');
    swap('#astrayPic', 'img/on-' + astray.id + '.webp');
    swap('#stripPic', 'img/strip-' + astray.id + '.webp');
    $('#verdict').text(same
      ? 'Matched. Astray is under the bottle, in ' + astray.name.toLowerCase() + '.'
      : astray.name + ' Astray on a ' + bike.name.toLowerCase() + ' bike. Match them to hide it.');
    $('#match').toggle(!same);
  }

  function save() {
    try { localStorage.setItem('astray-colors', JSON.stringify(picked)); } catch (e) { /* not saved */ }
  }

  $('.dots').on('change', 'input', function () { picked[this.name] = this.value; show(); save(); });
  $('#match').on('click', function () {
    picked.astray = picked.bike; show(); save();
    $('#astray-' + picked.astray).trigger('focus');
  });

  show();

  // Slide the bike and Astray in once both pictures are ready.
  Promise.all($('#bikePic, #astrayPic').get().map(i => i.decode().catch(() => {}))).then(() => $('.scene').addClass('go'));

  // The film: phones get the square version. It plays only while it's on screen.
  const video = $('#filmVideo')[0], $button = $('#filmButton');
  const file = 'video/astray-' + (matchMedia('(max-width: 640px)').matches ? 'square' : 'wide');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches || (navigator.connection && navigator.connection.saveData);
  let wanted = !calm;
  video.poster = file + '.webp';
  const play = () => {
    if (!video.src) video.src = file + '.mp4';
    video.play().catch(() => {});
  };
  $(video).on('play pause', () => $button.text(video.paused ? 'Play' : 'Pause'));
  $button.on('click', () => { wanted = video.paused; if (wanted) play(); else video.pause(); });
  new IntersectionObserver(seen => {
    if (seen[seen.length - 1].isIntersecting && wanted) play(); else video.pause();
  }, { threshold: 0.25 }).observe(video);
});
