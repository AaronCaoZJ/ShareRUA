// Loaded before the catalog UI. Keep HF popularity separate from authorship credit.
const Impact = (() => {
  let order = 'week', expanded = false, communityView = 'individuals';
  const tr = (zh,en) => LANG === 'zh' ? zh : en;
  const rows = () => CATALOG.datasets.filter(d => d.validation_status === 'PASS' &&
    !d.is_example && !d.is_preview && !d.is_superseded && d.hf_dataset_id);
  const metrics = d => CATALOG.impact?.repos[d.hf_dataset_id] || {};
  const fmt = n => Number.isFinite(n) ? n.toLocaleString() : '—';
  const total = list => {
    const values = [...new Map(list.map(d => [d.hf_dataset_id, metrics(d).downloads])).values()]
      .filter(Number.isFinite);
    return values.length ? values.reduce((a,b) => a+b,0) : null;
  };

  function badges(d){
    const m = metrics(d);
    const rising = m.previous > 0 && m.week >= 2*m.previous && m.week >= 20;
    return (m.downloadsAllTime >= 1000 ? `<span class="pill blue" title="${tr('累计下载','Lifetime downloads')}">1K+ ↓</span>` : '') +
      (rising ? `<span class="pill green" title="${tr('近 7 天下载至少 20 次且较上周翻倍','At least 20 downloads this week and double the previous week')}">↗ ${tr('新星','Rising star')}</span>` : '');
  }

  function spark(values){
    if(!values?.every(Number.isFinite) || values.length !== 7) return '';
    const max = Math.max(...values,1);
    const points = values.map((n,i) => `${i*10+1},${19-17*n/max}`).join(' ');
    return `<svg width="62" height="21" viewBox="0 0 62 21" role="img"><title>${tr('每日下载','Daily downloads')}: ${values.join(', ')}</title>
      <polyline points="${points}" stroke="currentColor" fill="none" stroke-width="2" stroke-linejoin="round"/></svg>`;
  }

  function logoFor(label, name){
    const n = (name || '').toLowerCase();
    const s = (label || '').toLowerCase();
    if(n.includes('sharerua')) return 'assets/sharerua-logo.svg';
    if(s.includes('msra') || s.includes('microsoft')) return 'assets/orgs/msra.svg';
    if(s.includes('starvla')) return 'assets/orgs/starvla.svg';
    if(s.includes('mll')) return 'assets/orgs/mll-lab.png';
    if(s.includes('openeta') || s.includes('openmoss')) return 'assets/orgs/openmoss.png';
    if(s.includes('hkust')) return 'assets/orgs/hkust.svg';
    return '';
  }

  function renderOrgMark(label){
    const src = logoFor(label, '');
    return src
      ? `<span class="impact-logo-box"><img src="${src}" alt="" loading="lazy"></span>`
      : `<b>${esc(initials(label))}</b>`;
  }

  function renderCardLogo(item, org){
    const label = org ? item.affiliation : (item.affiliation || item.name);
    const src = logoFor(label, org ? '' : item.name);
    if(src) return `<span class="impact-card-logo"><img src="${src}" alt="" loading="lazy"></span>`;
    return `<span class="impact-card-logo is-fallback">${esc(initials(item[org ? 'affiliation' : 'name']))}</span>`;
  }

  function renderCommunity(){
    const org = communityView === 'orgs';
    const field = org ? 'affiliation' : 'name';
    const items = enrich((org ? CATALOG.organizations : CATALOG.contributors) || [],org);
    const top = sortRankingRows(items,'overall',field).slice(0,3);
    const root = document.getElementById('impactCommunity');
    root.hidden = !items.length && !(CATALOG.contributors || []).length;
    root.innerHTML = `
      <div class="panel-head impact-comm-head">
        <div class="impact-comm-title">
          <h2>${tr('社区贡献榜','Community Leaderboard')}</h2>
          <span class="impact-comm-sub">${tr('按综合贡献分排行 · 点击卡片查看主页','Ranked by contribution score · Click for profile')}</span>
        </div>
        <div class="impact-comm-actions">
          <div class="impact-seg" role="group" aria-label="${tr('榜单视图','Leaderboard view')}">
            <button type="button" class="${org?'':'on'}" data-view="individuals" aria-pressed="${!org}">${tr('个人 / 团队','Individuals')}</button>
            <button type="button" class="${org?'on':''}" data-view="orgs" aria-pressed="${org}">${tr('机构 / 实验室','Organizations')}</button>
          </div>
          <button type="button" class="btn sm" data-all>${tr('完整榜单','Full leaderboard')} →</button>
        </div>
      </div>
      <div class="impact-top">${top.map((x,i)=>{
        const sub = org
          ? (x.pioneer_scenes?.length
              ? tr(`${x.pioneer_scenes.length} 个先驱场景`,`${x.pioneer_scenes.length} pioneer scenes`)
              : tr(`${x.member_count || 1} 个贡献团队`,`${x.member_count || 1} contributor(s)`))
          : (x.affiliation || tr('独立贡献者','Independent'));
        const hasHf = Number.isFinite(x.hf30);
        const hfTip = tr(`近 30 天公开 HF 下载量（覆盖 ${x.coverage} 个仓库）`,`30-day public HF downloads (coverage ${x.coverage})`);
        return `
        <button type="button" class="impact-card" data-name="${esc(x[field])}">
          <div class="impact-card-head">
            <span class="impact-medal r${i+1}">${i+1}</span>
            ${renderCardLogo(x, org)}
            <div class="impact-card-id">
              <span class="impact-card-name" title="${esc(x[field])}">${esc(x[field])}</span>
              <span class="impact-card-sub" title="${esc(sub)}">${esc(sub)}</span>
            </div>
            <span class="impact-card-arrow" aria-hidden="true">→</span>
          </div>
          <div class="impact-card-stats">
            <div class="impact-stat">
              <span class="impact-stat-val">${fmt(x.datasets)}</span>
              <span class="impact-stat-lbl">${tr('数据集','Datasets')}</span>
            </div>
            <div class="impact-stat">
              <span class="impact-stat-val">${fmt(x.episodes)}</span>
              <span class="impact-stat-lbl">${tr('多轮轨迹','Episodes')}</span>
            </div>
            <div class="impact-stat" title="${esc(hfTip)}">
              <span class="impact-stat-val ${hasHf?'is-blue':'is-muted'}">${hasHf?'↓ '+fmt(x.hf30):'—'}</span>
              <span class="impact-stat-lbl">HF 30d</span>
            </div>
          </div>
        </button>`;
      }).join('')}</div>`;
    root.onclick = e => {
      const b = e.target.closest('button');
      if(!b) return;
      if(b.dataset.name) return profile(communityView,b.dataset.name);
      if(b.dataset.view){
        communityView = b.dataset.view;
        renderCommunity();
        root.querySelector('[aria-pressed=true]').focus({preventScroll:true});
      } else {
        switchTab('contributors');
        setContribView(communityView);
      }
    };
  }

  function render(){
    renderCommunity();
    const list = rows();
    const root = document.getElementById('impact');
    root.hidden = !list.length;
    if(root.hidden) return;
    const known = list.filter(d => Number.isFinite(metrics(d).downloads));
    const peak = Math.max(1,...known.map(d => metrics(d).downloads));
    const weekly = list.some(d => Number.isFinite(metrics(d).week));
    const mode = !known.length ? 'latest' : order;
    const key = mode === 'week' && !weekly ? 'downloads' : mode;
    const value = d => key === 'latest' ? (Date.parse(d.submitted_at) || 0) : (metrics(d)[key] ?? -1);
    list.sort((a,b) => value(b)-value(a) || (metrics(b).downloads ?? -1)-(metrics(a).downloads ?? -1)
      || a.slug.localeCompare(b.slug));
    const options = [
      ['week',tr('热门','Trending')], ['downloads',tr('下载最多','Most downloaded')],
      ['likes',tr('点赞最多','Most liked')], ['latest',tr('最新提交','Latest')]
    ];
    const allOrgs = sortRankingRows(
      (CATALOG.organizations || []).filter(o => o.affiliation !== 'Independent Contributors'),
      'overall', 'affiliation'
    );
    const directOrgs = allOrgs.filter(o => (o.full_verified_datasets || 0) > 0
      && !(typeof isCommunityCuratedCredit === 'function' && isCommunityCuratedCredit(o, true)));
    const orgs = (directOrgs.length ? directOrgs : allOrgs).slice(0, 6);
    const extraOrgs = allOrgs.length - orgs.length;
    const subtitle = !known.length ? tr('按最新提交排序','Latest submissions') :
      (mode === 'week' ? (weekly ? tr('按近 7 天新增下载排序','Ranked by 7-day downloads') :
        tr('按近 30 天下载排序','Ranked by 30-day downloads')) :
        options.find(([k]) => k === mode)[1]);
    root.innerHTML = `
      <div class="impact-orgs"><span>${tr('贡献者来自','Contributors from')}</span>
        ${orgs.map(o => `<button type="button" data-org="${esc(o.affiliation)}" title="${esc(o.affiliation)}">${renderOrgMark(o.affiliation)}<span>${esc(o.affiliation)}</span></button>`).join('')}
        ${extraOrgs > 0 ? `<button type="button" class="impact-orgs-more" data-orgs-all>+${extraOrgs} ${tr('更多','more')} →</button>` : ''}
      </div>
      <div class="panel-head"><h2>${tr('热门数据集','Trending Datasets')}</h2>
        <div class="chip-row">${options.map(([k,label]) => `<button type="button" data-order="${k}" class="chip ${mode===k?'on':''}" aria-pressed="${mode===k}" ${!known.length && k!=='latest'?'disabled':''}>${label}</button>`).join('')}</div>
      </div>
      <div class="impact-info"><span>${subtitle}</span>
        ${known.length ? `<span>${tr('近 30 天 HF 下载','30d HF downloads')} <strong>${fmt(total(list))}</strong></span>` : ''}
      </div>
      <div class="impact-grid impact-head"><span>#</span><span>${tr('数据集 / 贡献者','Dataset / Contributor')}</span>
        <span>${tr('轨迹','Episodes')}</span><span>${known.length ? 'HF ↓ 30d' : ''}</span><span>${key==='latest'?tr('提交日期','Submitted'):weekly?'↓ 7d':''}</span><span>${known.length ? '♥ Likes' : ''}</span><span></span></div>
      ${list.slice(0, expanded ? list.length : 5).map((d,i) => {
        const m = metrics(d);
        const url = 'https://huggingface.co/datasets/'+d.hf_dataset_id.split('/').map(encodeURIComponent).join('/');
        return `<div class="impact-grid impact-row">
          <span class="impact-rank">${value(d)<0 || (key==='latest' && !value(d))?'—':i+1}</span>
          <div class="impact-name"><a href="${esc(url)}" target="_blank" rel="noopener">${esc(d.title)}</a>
            <div>${esc((d.contributors || []).map(p=>p.name).join(', '))} ${badges(d)}</div></div>
          <span class="impact-eps">${fmt(d.episodes)}</span>
          <strong class="impact-count">${Number.isFinite(m.downloads) ? '↓ ' + fmt(m.downloads) : ''}</strong>
          <span class="impact-week ${key==='latest'?'date':weekly?'weekly':'bar'}">${key==='latest'
            ? esc(d.submitted_at||'—') : weekly ? spark(m.daily)+fmt(m.week)
            : Number.isFinite(m.downloads) ? `<meter min="0" max="${peak}" value="${m.downloads}" aria-label="HF 30d"></meter>` : ''}</span>
          <span class="impact-likes">${Number.isFinite(m.likes) ? '♥ ' + fmt(m.likes) : ''}</span>
          <div class="impact-links">${d.review_url || d.hf_review_url ? `<button class="btn sm" data-review="${esc(d.slug)}">${tr('预览','Preview')}</button>` : ''}
          <a class="btn sm" target="_blank" rel="noopener" href="${esc(url)}">HF ↗</a></div></div>`;
      }).join('')}
      <div class="impact-foot">
        ${list.length>5?`<button class="btn sm" data-more aria-expanded="${expanded}">${expanded?tr('收起','Show less'):tr('查看全部','Show all')+' ('+list.length+')'}</button>`:''}
        <button class="btn sm" data-community>${tr('浏览全部数据集','Explore datasets')} ↓</button>
      </div>`;
    root.onclick = e => {
      const b = e.target.closest('button');
      if(!b) return;
      const x = b.dataset;
      if(x.review) return openReviewBySlug(x.review);
      if(x.org) return profile('orgs',x.org);
      if('orgsAll' in x){ switchTab('contributors'); setContribView('orgs'); return; }
      if('community' in x) return document.getElementById('datasetGalleryPanel').scrollIntoView();
      if(x.order){ order=x.order; expanded=false; }
      if('more' in x) expanded=!expanded;
      render();
      if(x.order) root.querySelector('[aria-pressed=true]').focus({preventScroll:true});
      else if(!expanded) root.scrollIntoView({block:'start'});
    };
  }

  function initials(name){
    const parts = name.split(/\s+/).filter(x => x !== '/');
    return (parts.length>1 ? parts.map(x=>x[0]).join('') : name).slice(0,2).toUpperCase();
  }

  function enrich(items,org,customDatasets){
    const datasets = Array.isArray(customDatasets) ? customDatasets : rows();
    return items.map(item => {
      const match = p => org
        ? (typeof splitOrgLabels === 'function'
            ? splitOrgLabels(p.affiliation).some(x => x.toLowerCase() === item.affiliation.toLowerCase())
            : normalizeOrgLabel(p.affiliation).toLowerCase() === item.affiliation.toLowerCase())
        : (p.name||'').trim().toLowerCase() === item.name.trim().toLowerCase();
      const matched = item.is_preview ? [] : datasets.filter(d => (d.contributors||[]).some(match));
      const hits = matched.filter(d => Number.isFinite(metrics(d).downloads));
      return {...item, hf30:total(matched), coverage:hits.length+'/'+matched.length};
    });
  }

  function profile(view,name){
    switchTab('contributors');
    setContribView(view);
    const org = view === 'orgs';
    const idx = (org ? renderedOrgsCache : renderedContribsCache)
      .findIndex(x => (org ? x.affiliation : x.name) === name);
    if(idx>=0){
      (org ? openOrgDetailModal : openContributorDetailModal)(idx);
      history.replaceState(null,'','#contributors/'+view+'/'+encodeURIComponent(name));
    }
  }

  function permalink(view,name){
    const hash = '#contributors/'+view+'/'+encodeURIComponent(name);
    return `<a class="btn sm" target="_blank" rel="noopener" href="${esc(hash)}">${tr('独立链接','Permalink')} ↗</a>`;
  }

  function cell(item){
    return `<td class="col-c">${fmt(item.hf30)}</td>`;
  }
  function pills(d){
    return Number.isFinite(metrics(d).downloads) ?
      `<span class="pill">HF ↓ ${fmt(metrics(d).downloads)} · 30d</span>${badges(d)}` : '';
  }
  return {render,enrich,profile,permalink,cell,pills,logoFor};
})();
