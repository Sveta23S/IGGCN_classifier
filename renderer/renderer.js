const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');
const saveReportBtn = document.getElementById('saveReportBtn');
const saveGraphBtn = document.getElementById('saveGraphBtn');
const zoomRange = document.getElementById('zoomRange');
const zoomValue = document.getElementById('zoomValue');

let lastInferenceResponse = null;
let currentZoom = 1;
const LOCALIZATION_THRESHOLD = 0.45;
const CLASS_COLORS = {
  cfsz: [255, 165, 0],
  gnsz: [255, 0, 0],
  absz: [46, 204, 113],
  ctsz: [128, 0, 128],
  mild: [255, 165, 0],
  danger: [255, 0, 0],
  seizure: [255, 0, 0],
};

function setStatus(text) {
  statusEl.textContent = text;
}

async function pickFile(targetId) {
  const path = await window.electronAPI.selectFile();
  if (path) {
    document.getElementById(targetId).value = path;
  }
}

function toggleScanMode() {
  const isWholeMode = document.getElementById('scanModeWhole').checked;
  const windowParams = document.getElementById('windowModeParams');
  if (windowParams) {
    windowParams.style.display = isWholeMode ? 'none' : 'block';
  }
  if (!isWholeMode) {
    updateWindowDuration();
  }
}

function updateWindowDuration() {
  const startSec = Number(document.getElementById('startSec').value || 0);
  const endSec = Number(document.getElementById('endSec').value || 12);
  const duration = Math.max(0, endSec - startSec);
  const label = document.getElementById('windowDurationLabel');
  if (label) {
    label.textContent = `Длительность: ${duration} сек`;
  }
}

function updateZoom(value) {
  currentZoom = parseFloat(value);
  if (zoomValue) zoomValue.textContent = `${currentZoom}x`;
  if (lastInferenceResponse) {
    renderWave(lastInferenceResponse);
  }
}

function getFinalLabel(item) {
  if (!item) return null;
  if (item.final_label) return item.final_label;
  if (item.binary_pred === 1) {
    return item.multiclass_label || item.grouped_label || 'seizure';
  }
  return 'no_seiz';
}

function getHighlightColor(item, alpha = 0.2) {
  const label = getFinalLabel(item);
  const rgb = CLASS_COLORS[label];
  if (!rgb) return null;
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
}

function getChannelName(wave, chIdx) {
  if (wave && Array.isArray(wave.channel_names) && wave.channel_names[chIdx]) {
    return String(wave.channel_names[chIdx]);
  }
  return `Ch${chIdx + 1}`;
}

function getNormalizedChannelImportance(item, chIdx) {
  if (!item || !Array.isArray(item.channel_importance) || chIdx >= item.channel_importance.length) {
    return null;
  }
  const values = item.channel_importance
    .map(v => Number(v))
    .filter(v => Number.isFinite(v) && v >= 0);
  if (!values.length) return null;
  const maxVal = Math.max(...values);
  if (!(maxVal > 0)) return null;
  const score = Number(item.channel_importance[chIdx]);
  if (!Number.isFinite(score) || score < 0) return null;
  return Math.max(0, Math.min(1, score / maxVal));
}

// Добавляем слушатели для автоматического обновления длительности
window.addEventListener('DOMContentLoaded', () => {
  const startSecInput = document.getElementById('startSec');
  const endSecInput = document.getElementById('endSec');
  if (startSecInput) startSecInput.addEventListener('input', updateWindowDuration);
  if (endSecInput) endSecInput.addEventListener('input', updateWindowDuration);
});

async function run() {
  setStatus('Анализ...');
  resultEl.textContent = '';

  // Сброс масштаба при новом анализе
  currentZoom = 1;
  if (zoomRange) zoomRange.value = 1;
  if (zoomValue) zoomValue.textContent = '1x';

  const edfPath = document.getElementById('edfPath').value;
  if (!edfPath) {
    resultEl.textContent = 'Ошибка: Укажите путь к EDF файлу';
    setStatus('Ошибка');
    return;
  }

  const isWholeMode = document.getElementById('scanModeWhole').checked;

  try {
    const payload = {
      binaryModelPath: undefined, // Используется значение по умолчанию
      groupedModelPath: undefined, // Используется значение по умолчанию
      edf: edfPath,
      exportWave: document.getElementById('exportWave').checked,
    };

    if (isWholeMode) {
      // Режим: анализ всего файла (фиксированные параметры окна)
      payload.startSec = 0;
      payload.durationSec = 12;  // Длительность окна: 12 секунд
      payload.scanEdf = true;
      payload.windowStepSec = 12;  // Шаг окна: 12 секунд
      payload.limitEndSec = undefined;
    } else {
      // Режим: анализ выбранного интервала (несколько окон)
      const startSec = Number(document.getElementById('startSec').value || 0);
      const endSec = Number(document.getElementById('endSec').value || 12);
      const totalDuration = endSec - startSec;

      if (startSec < 0) {
        resultEl.textContent = 'Ошибка: Начало интервала не может быть отрицательным';
        setStatus('Ошибка');
        return;
      }

      if (totalDuration <= 0) {
        resultEl.textContent = 'Ошибка: Конец интервала должен быть больше начала';
        setStatus('Ошибка');
        return;
      }

      // Проверка кратности 12 секундам
      if (totalDuration % 12 !== 0) {
        resultEl.textContent = `Ошибка: Длительность интервала (${totalDuration}с) должна быть кратна 12 секундам (размеру окна)`;
        setStatus('Ошибка');
        return;
      }

      payload.startSec = startSec;
      payload.durationSec = 12; // Размер одного окна
      payload.scanEdf = true;   // Используем режим сканирования для интервала
      payload.windowStepSec = 12;
      payload.limitEndSec = endSec; // Добавим новый параметр для ограничения конца сканирования
    }

    const response = await window.electronAPI.runInference(payload);

    if (response.error) {
      throw new Error(response.error);
    }

    if (!isWholeMode && response.file_duration_sec) {
      const endSec = Number(document.getElementById('endSec').value);
      if (endSec > response.file_duration_sec) {
        throw new Error(`Конец интервала (${endSec}с) превышает длительность файла (${response.file_duration_sec.toFixed(2)}с)`);
      }
    }

    lastInferenceResponse = response;

    // prepare display without huge waveform values
    const display = JSON.parse(JSON.stringify(response));
    if (display.waveform && display.waveform.values) {
      const isMultiChannel = Array.isArray(display.waveform.values[0]);
      display.waveform_summary = {
        fs: display.waveform.fs,
        duration_sec: display.waveform.duration_sec,
        min: display.waveform.min,
        max: display.waveform.max,
        n_channels: display.waveform.n_channels || (isMultiChannel ? display.waveform.values.length : 1),
        points_per_channel: isMultiChannel
          ? (display.waveform.values[0] ? display.waveform.values[0].length : 0)
          : display.waveform.values.length,
      };
      delete display.waveform.values;
    }
    if (display.mode === 'edf_single') {
      display.prediction_summary = {
        final_label: getFinalLabel(display),
        stage2_source: display.stage2_source || null,
        top_channels: display.top_channels || [],
      };
    }
    resultEl.textContent = JSON.stringify(display, null, 2);
    renderWave(response);

    saveReportBtn.disabled = false;
    saveGraphBtn.disabled = false;

    setStatus('Готово');
  } catch (err) {
    resultEl.textContent = String(err);
    renderWave(null);
    saveReportBtn.disabled = true;
    saveGraphBtn.disabled = true;
    setStatus('Ошибка');
  }
}

async function saveReport() {
  if (!lastInferenceResponse) return;

  try {
    const content = JSON.stringify(lastInferenceResponse, null, 2);
    const edfName = document.getElementById('edfPath').value.split(/[\\\/]/).pop().split('.')[0];
    const defaultPath = `report_${edfName}_${new Date().getTime()}.json`;

    const success = await window.electronAPI.saveFile({
      content,
      defaultPath,
      filters: [{ name: 'JSON Files', extensions: ['json'] }]
    });

    if (success) {
      alert('Отчет успешно сохранен');
    }
  } catch (err) {
    alert('Ошибка при сохранении отчета: ' + err.message);
  }
}

async function saveGraph() {
  const canvas = document.getElementById('waveCanvas');
  if (!canvas) return;

  try {
    const content = canvas.toDataURL('image/png');
    const edfName = document.getElementById('edfPath').value.split(/[\\\/]/).pop().split('.')[0];
    const defaultPath = `graph_${edfName}_${new Date().getTime()}.png`;

    const success = await window.electronAPI.saveFile({
      content,
      defaultPath,
      filters: [{ name: 'Images', extensions: ['png'] }]
    });

    if (success) {
      alert('График успешно сохранен');
    }
  } catch (err) {
    alert('Ошибка при сохранении графика: ' + err.message);
  }
}

window.pickFile = pickFile;
window.run = run;
window.saveReport = saveReport;
window.saveGraph = saveGraph;
window.updateZoom = updateZoom;

function renderWave(resp) {
  const canvas = document.getElementById('waveCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  // Высота оси времени
  const timeAxisHeight = 40;
  // Базовая ширина канваса
  const baseWidth = 1200;
  // Базовая высота для 19 каналов
  const baseHeight = 950;

  // Устанавливаем новую ширину на основе масштаба
  canvas.width = baseWidth * currentZoom;
  // Устанавливаем высоту: базовая высота + место под ось времени
  canvas.height = baseHeight + timeAxisHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!resp || !resp.waveform || !resp.waveform.values || !resp.waveform.values.length) {
    ctx.fillStyle = '#999';
    ctx.font = '14px Arial';
    ctx.fillText('Нет данных для визуализации (включите «Визуализация» и скан EDF)', 10, 24);
    return;
  }

  const wave = resp.waveform;
  const windows = resp.windows || [];

  // Для режима интервала/сканирования используем длительность из waveform
  // или разницу между последним и первым окном
  const isSingleWindow = resp.mode === 'edf_single';
  let duration = wave.duration_sec;

  if (!duration) {
    if (windows.length > 0) {
      duration = windows[windows.length - 1].end_sec - windows[0].start_sec;
    } else {
      duration = 1;
    }
  }

  // Определяем структуру данных: массив массивов (каналы) или один массив (старый формат)
  const isMultiChannel = Array.isArray(wave.values[0]);
  const nChannels = isMultiChannel ? wave.values.length : 1;
  const channelHeight = baseHeight / nChannels;
  const min = wave.min ?? (isMultiChannel ? Math.min(...wave.values.flat()) : Math.min(...wave.values));
  const max = wave.max ?? (isMultiChannel ? Math.max(...wave.values.flat()) : Math.max(...wave.values));

  // Отрисовка для каждого канала
  for (let chIdx = 0; chIdx < nChannels; chIdx++) {
    const yOffset = chIdx * channelHeight;
    const channelTop = yOffset;
    const channelBottom = yOffset + channelHeight;

    // Получаем данные для текущего канала
    const channelVals = isMultiChannel ? wave.values[chIdx] : wave.values;

    // 1. Сначала рисуем фон приступов для этого канала
    ctx.save();
    if (isSingleWindow) {
      if (resp.binary_pred === 1) {
        const score = getNormalizedChannelImportance(resp, chIdx);
        const color = getHighlightColor(resp, score === null ? 0.15 : (0.08 + 0.28 * score));
        if (color && (score === null || score >= LOCALIZATION_THRESHOLD)) {
          ctx.fillStyle = color;
          ctx.fillRect(0, channelTop, canvas.width, channelHeight);
        }
      }
    } else {
      const timeOffset = windows.length > 0 ? windows[0].start_sec : 0;
      windows.forEach(w => {
        if (w.binary_pred === 1) {
          const x0 = ((w.start_sec - timeOffset) / duration) * canvas.width;
          const x1 = ((w.end_sec - timeOffset) / duration) * canvas.width;
          const score = getNormalizedChannelImportance(w, chIdx);
          const color = getHighlightColor(w, score === null ? 0.15 : (0.08 + 0.28 * score));
          if (color && (score === null || score >= LOCALIZATION_THRESHOLD)) {
            ctx.fillStyle = color;
            ctx.fillRect(x0, channelTop, Math.max(1, x1 - x0), channelHeight);
          }
        }
      });
    }
    ctx.restore();

    // 2. Рисуем разделительную линию между каналами
    ctx.strokeStyle = '#ddd';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, channelBottom);
    ctx.lineTo(canvas.width, channelBottom);
    ctx.stroke();

    // 3. Рисуем имя канала слева
    ctx.fillStyle = '#333';
    ctx.font = '10px Arial';
    ctx.textAlign = 'left';
    ctx.fillText(getChannelName(wave, chIdx), 4, channelTop + 12);

    // 4. Рисуем сигнал канала ПОВЕРХ фона
    ctx.strokeStyle = '#0066cc';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < channelVals.length; i++) {
      const x = (i / Math.max(1, channelVals.length - 1)) * canvas.width;
      const yNorm = (channelVals[i] - min) / ((max - min) || 1);
      const y = channelBottom - yNorm * channelHeight;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Отрисовка оси времени
  ctx.save(); // Сохраняем состояние перед осью
  const axisY = baseHeight;
  ctx.strokeStyle = '#333';
  ctx.fillStyle = '#333';
  ctx.lineWidth = 2;
  ctx.font = '12px Arial';
  ctx.textAlign = 'center';

  // Линия оси
  ctx.beginPath();
  ctx.moveTo(0, axisY);
  ctx.lineTo(canvas.width, axisY);
  ctx.stroke();

  // Подпись оси (единицы измерения)
  ctx.textAlign = 'right';
  ctx.fillText('Время (сек)', canvas.width - 5, axisY + 35);
  ctx.textAlign = 'center';

  // Засечки времени
  const stepSec = 12;
  ctx.lineWidth = 1;
  for (let t = 0; t <= duration; t += stepSec) {
    const x = (t / duration) * canvas.width;

    ctx.beginPath();
    ctx.moveTo(x, axisY);
    ctx.lineTo(x, axisY + 10);
    ctx.stroke();

    const displayTime = isSingleWindow ? (t + (resp.start_sec || 0)) : (t + (windows.length > 0 ? windows[0].start_sec : 0));
    const dispMinutes = Math.floor(displayTime / 60);
    const dispSeconds = Math.floor(displayTime % 60);
    const dispTimeStr = `${dispMinutes}:${dispSeconds.toString().padStart(2, '0')}`;
    const label = `${dispTimeStr} (${displayTime}с)`;
    ctx.fillText(label, x, axisY + 25);
  }
  ctx.restore();
}

// --- Tooltip implementation ---
const tooltip = document.createElement('div');
tooltip.style.position = 'absolute';
tooltip.style.background = 'rgba(0, 0, 0, 0.8)';
tooltip.style.color = '#fff';
tooltip.style.padding = '4px 8px';
tooltip.style.borderRadius = '4px';
tooltip.style.fontSize = '12px';
tooltip.style.pointerEvents = 'none';
tooltip.style.display = 'none';
tooltip.style.zIndex = '9999';
tooltip.style.whiteSpace = 'nowrap';
document.body.appendChild(tooltip);

const waveCanvas = document.getElementById('waveCanvas');
waveCanvas.addEventListener('mousemove', (e) => {
  if (!lastInferenceResponse || !lastInferenceResponse.waveform) {
    tooltip.style.display = 'none';
    return;
  }

  const rect = waveCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  const baseHeight = 950;
  // Check if inside graph area
  if (y > baseHeight) {
    tooltip.style.display = 'none';
    return;
  }

  const wave = lastInferenceResponse.waveform;
  const isMultiChannel = Array.isArray(wave.values[0]);
  const nChannels = isMultiChannel ? wave.values.length : 1;
  const channelHeight = baseHeight / nChannels;

  const chIdx = Math.floor(y / channelHeight);
  if (chIdx < 0 || chIdx >= nChannels) return;

  const channelVals = isMultiChannel ? wave.values[chIdx] : wave.values;
  
  // Map x to index
  // canvas.width is the full width in pixels
  const idx = Math.floor((x / waveCanvas.width) * (channelVals.length - 1));
  
  if (idx >= 0 && idx < channelVals.length) {
    const val = channelVals[idx];
    // Convert to uV (assuming input is Volts)
    const valUV = val * 1e6;
    
    // Calculate time
    let duration = wave.duration_sec;
    // Fallback logic just in case
    if (!duration) {
       const windows = lastInferenceResponse.windows || [];
       if (windows.length > 0) duration = windows[windows.length - 1].end_sec - windows[0].start_sec;
       else duration = 1;
    }
    
    const timeSec = (x / waveCanvas.width) * duration;
    // Add offset if single window or interval
    const startOffset = lastInferenceResponse.mode === 'edf_single' 
        ? (lastInferenceResponse.start_sec || 0) 
        : (lastInferenceResponse.windows && lastInferenceResponse.windows.length > 0 ? lastInferenceResponse.windows[0].start_sec : 0);
    
    const absTime = timeSec + startOffset;

    tooltip.innerHTML = `<strong>${getChannelName(wave, chIdx)}</strong><br>Time: ${absTime.toFixed(2)}s<br>Amp: ${valUV.toFixed(2)} µV`;
    tooltip.style.display = 'block';
    
    // Position tooltip near mouse but ensure it doesn't go off screen
    tooltip.style.left = (e.pageX + 15) + 'px';
    tooltip.style.top = (e.pageY + 15) + 'px';
  } else {
    tooltip.style.display = 'none';
  }
});

waveCanvas.addEventListener('mouseleave', () => {
  tooltip.style.display = 'none';
});
